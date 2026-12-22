using System.Numerics;
using System.Runtime.InteropServices;
using XivFaceCap.Core.Model;
using XivFaceCap.Core.Profiles;

namespace XivFaceCap.Core.Processing;

/// <summary>
/// Accumulates overlapping local bone pose deltas from a <see cref="RigPoseProfile"/> using
/// hemisphere-consistent axis-angle rotation-vector blending and head-scale-normalized translations.
/// </summary>
public sealed class PoseDeltaSolver
{
    public const float DefaultMaxRotationRadians = 80f * (MathF.PI / 180f);
    public const float DefaultMaxTranslationMeters = 0.08f;
    public const float MinScaleFactor = 0.25f;
    public const float MaxScaleFactor = 4.0f;
    public const float WeightEpsilon = 1e-4f;
    public const float RotationEpsilon = 1e-5f;
    public const float TranslationEpsilon = 1e-6f;

    private const float QuaternionEpsilonSquared = 1e-12f;
    private const float LogSmallSinThreshold = 1e-6f;
    private const float ExpSmallThetaSquaredThreshold = 1e-8f;

    private readonly float _maxRotationRadians;
    private readonly float _maxTranslationMeters;
    private readonly CompiledBoneDelta[]?[] _compiledDeltas = new CompiledBoneDelta[BlendShapeNames.Count][];
    private readonly Dictionary<string, BoneAccumulator> _accumulators = new(StringComparer.Ordinal);
    private readonly List<BoneDelta> _outputBuffer = [];

    private float _referenceHeadScale = 1.0f;
    private bool _hasEntries;

    public PoseDeltaSolver(
        float maxRotationRadians = DefaultMaxRotationRadians,
        float maxTranslationMeters = DefaultMaxTranslationMeters)
    {
        _maxRotationRadians = float.IsFinite(maxRotationRadians) && maxRotationRadians > 0f
            ? Math.Min(maxRotationRadians, MathF.PI)
            : DefaultMaxRotationRadians;

        _maxTranslationMeters = float.IsFinite(maxTranslationMeters) && maxTranslationMeters > 0f
            ? maxTranslationMeters
            : DefaultMaxTranslationMeters;
    }

    public static Vector3 QuaternionToRotationVector(Quaternion q)
    {
        if (!float.IsFinite(q.X) || !float.IsFinite(q.Y) || !float.IsFinite(q.Z) || !float.IsFinite(q.W))
        {
            return Vector3.Zero;
        }

        float lengthSquared = q.LengthSquared();
        if (lengthSquared < QuaternionEpsilonSquared || !float.IsFinite(lengthSquared))
        {
            return Vector3.Zero;
        }

        Quaternion unit = Quaternion.Normalize(q);
        if (unit.W < 0f)
        {
            unit = new Quaternion(-unit.X, -unit.Y, -unit.Z, -unit.W);
        }

        Vector3 vectorPart = new(unit.X, unit.Y, unit.Z);
        float sinHalfAngle = vectorPart.Length();

        if (sinHalfAngle < LogSmallSinThreshold)
        {
            float invW = 1f / unit.W;
            float ratio = sinHalfAngle * invW;
            float scale = 2f * invW * (1f - ((ratio * ratio) / 3f));
            return vectorPart * scale;
        }

        float halfAngle = MathF.Atan2(sinHalfAngle, unit.W);
        float angle = 2f * halfAngle;
        return vectorPart * (angle / sinHalfAngle);
    }

    public static Quaternion RotationVectorToQuaternion(Vector3 rotVec)
    {
        if (!float.IsFinite(rotVec.X) || !float.IsFinite(rotVec.Y) || !float.IsFinite(rotVec.Z))
        {
            return Quaternion.Identity;
        }

        float thetaSquared = rotVec.LengthSquared();
        if (!float.IsFinite(thetaSquared))
        {
            return Quaternion.Identity;
        }

        if (thetaSquared < ExpSmallThetaSquaredThreshold)
        {
            float sinFactor = 0.5f - (thetaSquared / 48f);
            float cosHalf = 1f - (thetaSquared / 8f);
            return Quaternion.Normalize(new Quaternion(
                rotVec.X * sinFactor,
                rotVec.Y * sinFactor,
                rotVec.Z * sinFactor,
                cosHalf));
        }

        float theta = MathF.Sqrt(thetaSquared);
        float halfTheta = 0.5f * theta;
        float generalSinFactor = MathF.Sin(halfTheta) / theta;
        Quaternion q = new(
            rotVec.X * generalSinFactor,
            rotVec.Y * generalSinFactor,
            rotVec.Z * generalSinFactor,
            MathF.Cos(halfTheta));

        return Quaternion.Normalize(q);
    }

    public void SetProfile(RigPoseProfile? profile)
    {
        Array.Clear(_compiledDeltas);
        _hasEntries = false;
        _referenceHeadScale = 1.0f;

        if (profile is null)
        {
            return;
        }

        if (float.IsFinite(profile.ReferenceHeadScale) && profile.ReferenceHeadScale > 0f)
        {
            _referenceHeadScale = profile.ReferenceHeadScale;
        }

        if (profile.Entries is null || profile.Entries.Count == 0)
        {
            return;
        }

        foreach (KeyValuePair<string, List<BoneDeltaEntry>> pair in profile.Entries)
        {
            if (!BlendShapeNames.TryParse(pair.Key, out BlendShapeId id))
            {
                continue;
            }

            List<BoneDeltaEntry>? sourceEntries = pair.Value;
            if (sourceEntries is null || sourceEntries.Count == 0)
            {
                continue;
            }

            List<CompiledBoneDelta> compiled = new(sourceEntries.Count);
            foreach (BoneDeltaEntry? entry in sourceEntries)
            {
                if (entry is null || string.IsNullOrWhiteSpace(entry.BoneName))
                {
                    continue;
                }

                if (!TryReadFiniteVector3(entry.Translation, out Vector3 translation))
                {
                    continue;
                }

                if (!TryReadValidQuaternion(entry.Rotation, out Quaternion rotation))
                {
                    continue;
                }

                Vector3 rotVec = QuaternionToRotationVector(rotation);
                compiled.Add(new CompiledBoneDelta(entry.BoneName, translation, rotVec));
            }

            if (compiled.Count > 0)
            {
                _compiledDeltas[(int)id] = compiled.ToArray();
                _hasEntries = true;
            }
        }
    }

    public IReadOnlyList<BoneDelta> Solve(ReadOnlySpan<float> blendShapeWeights, float actorHeadScale)
    {
        return Solve(blendShapeWeights, actorHeadScale, ReadOnlySpan<float>.Empty);
    }

    public IReadOnlyList<BoneDelta> Solve(
        ReadOnlySpan<float> blendShapeWeights,
        float actorHeadScale,
        ReadOnlySpan<float> channelMultipliers)
    {
        if (blendShapeWeights.Length != BlendShapeNames.Count)
        {
            throw new ArgumentException($"Expected exactly {BlendShapeNames.Count} blendshape weights, got {blendShapeWeights.Length}.", nameof(blendShapeWeights));
        }

        if (!channelMultipliers.IsEmpty && channelMultipliers.Length != BlendShapeNames.Count)
        {
            throw new ArgumentException($"Expected empty or {BlendShapeNames.Count} channel multipliers, got {channelMultipliers.Length}.", nameof(channelMultipliers));
        }

        if (!_hasEntries)
        {
            return Array.Empty<BoneDelta>();
        }

        float safeActorScale = float.IsFinite(actorHeadScale) && actorHeadScale > 0f
            ? actorHeadScale
            : _referenceHeadScale;
        float scaleFactor = Math.Clamp(safeActorScale / _referenceHeadScale, MinScaleFactor, MaxScaleFactor);

        _accumulators.Clear();

        for (int i = 0; i < BlendShapeNames.Count; i++)
        {
            float rawWeight = blendShapeWeights[i];
            if (!float.IsFinite(rawWeight) || rawWeight <= WeightEpsilon)
            {
                continue;
            }

            CompiledBoneDelta[]? deltas = _compiledDeltas[i];
            if (deltas is null)
            {
                continue;
            }

            float multiplier = channelMultipliers.IsEmpty
                ? 1.0f
                : (float.IsFinite(channelMultipliers[i]) ? Math.Clamp(channelMultipliers[i], 0f, 2.5f) : 1.0f);
            float weight = Math.Clamp(rawWeight, 0f, 1f) * multiplier;
            if (weight <= WeightEpsilon)
            {
                continue;
            }

            float translationWeight = weight * scaleFactor;

            for (int j = 0; j < deltas.Length; j++)
            {
                CompiledBoneDelta delta = deltas[j];
                ref BoneAccumulator accumulator = ref CollectionsMarshal.GetValueRefOrAddDefault(_accumulators, delta.BoneName, out _);
                accumulator.RotationVector += delta.RotationVector * weight;
                accumulator.Translation += delta.Translation * translationWeight;
            }
        }

        if (_accumulators.Count == 0)
        {
            return Array.Empty<BoneDelta>();
        }

        _outputBuffer.Clear();

        foreach (KeyValuePair<string, BoneAccumulator> pair in _accumulators)
        {
            Vector3 rotVec = pair.Value.RotationVector;
            Vector3 translation = pair.Value.Translation;

            float angle = rotVec.Length();
            if (!float.IsFinite(angle))
            {
                rotVec = Vector3.Zero;
                angle = 0f;
            }
            else if (angle > _maxRotationRadians)
            {
                rotVec *= _maxRotationRadians / angle;
                angle = _maxRotationRadians;
            }

            float translationLength = translation.Length();
            if (!float.IsFinite(translationLength))
            {
                translation = Vector3.Zero;
                translationLength = 0f;
            }
            else if (translationLength > _maxTranslationMeters)
            {
                translation *= _maxTranslationMeters / translationLength;
                translationLength = _maxTranslationMeters;
            }

            if (angle < RotationEpsilon && translationLength < TranslationEpsilon)
            {
                continue;
            }

            Quaternion rotationDelta = angle < RotationEpsilon
                ? Quaternion.Identity
                : RotationVectorToQuaternion(rotVec);
            Vector3 translationDelta = translationLength < TranslationEpsilon
                ? Vector3.Zero
                : translation;

            _outputBuffer.Add(new BoneDelta(pair.Key, translationDelta, rotationDelta));
        }

        if (_outputBuffer.Count == 0)
        {
            return Array.Empty<BoneDelta>();
        }

        _outputBuffer.Sort(static (left, right) => string.CompareOrdinal(left.BoneName, right.BoneName));
        return _outputBuffer.ToArray();
    }

    private static bool TryReadFiniteVector3(float[]? values, out Vector3 result)
    {
        if (values is null || values.Length != 3 ||
            !float.IsFinite(values[0]) || !float.IsFinite(values[1]) || !float.IsFinite(values[2]))
        {
            result = Vector3.Zero;
            return false;
        }

        result = new Vector3(values[0], values[1], values[2]);
        return true;
    }

    private static bool TryReadValidQuaternion(float[]? values, out Quaternion result)
    {
        if (values is null || values.Length != 4 ||
            !float.IsFinite(values[0]) || !float.IsFinite(values[1]) ||
            !float.IsFinite(values[2]) || !float.IsFinite(values[3]))
        {
            result = Quaternion.Identity;
            return false;
        }

        Quaternion q = new(values[0], values[1], values[2], values[3]);
        float lengthSquared = q.LengthSquared();
        if (!float.IsFinite(lengthSquared) || lengthSquared < QuaternionEpsilonSquared)
        {
            result = Quaternion.Identity;
            return false;
        }

        result = Quaternion.Normalize(q);
        return true;
    }

    private readonly record struct CompiledBoneDelta(
        string BoneName,
        Vector3 Translation,
        Vector3 RotationVector);

    private struct BoneAccumulator
    {
        public Vector3 RotationVector;
        public Vector3 Translation;
    }
}
