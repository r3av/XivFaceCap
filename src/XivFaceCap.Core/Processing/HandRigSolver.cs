using System.Numerics;
using XivFaceCap.Core.Model;

namespace XivFaceCap.Core.Processing;

/// <summary>
/// Pure .NET 10 BCL solver converting MediaPipe 21-point 3D world hand landmarks and VMC OSC
/// local bone quaternions into smoothed, mirrored, presence-ramped finger curl/splay targets,
/// wrist orientations, head-relative 3D wrist offsets, and analytic 2-bone arm IK solutions.
/// </summary>
public sealed class HandRigSolver
{
    private const float DegToRad = MathF.PI / 180f;
    private const float MinVecLenSq = 1e-8f;
    private const float QuaternionEpsilonSq = 1e-12f;

    private const float CanonicalHumanArmLengthMeters = 0.58f;
    private const float MinArmReachFraction = 0.15f;
    private const float MaxArmReachFraction = 0.96f;

    private const float ClavicleRollMaxRad = 18f * DegToRad;
    private const float ClavicleYawMaxRad = 10f * DegToRad;
    private const float HumeralTwistMaxRad = 55f * DegToRad;
    private const float ForearmTwistMaxRad = 85f * DegToRad;
    private const float ForearmTwistShare = 0.50f;
    public const float WristMaxDeviationRad = 75f * DegToRad;

    private const float McpCurlMinRad = -12f * DegToRad;
    private const float McpCurlMaxRad = 95f * DegToRad;
    private const float McpSplayMaxRad = 22f * DegToRad;
    private const float PipCurlMaxRad = 110f * DegToRad;
    private const float DipCurlMaxRad = 85f * DegToRad;
    private const float ThumbMaxDeviationRad = 60f * DegToRad;

    private const float IndexRestFanRad = 6f * DegToRad;
    private const float MiddleRestFanRad = 0f;
    private const float RingRestFanRad = -5f * DegToRad;
    private const float PinkyRestFanRad = -11f * DegToRad;

    private const float WristOffsetMinX = -0.65f;
    private const float WristOffsetMaxX = 0.65f;
    private const float WristOffsetMinY = -0.75f;
    private const float WristOffsetMaxY = 0.45f;
    private const float WristOffsetMinZ = 0.06f;
    private const float WristOffsetMaxZ = 0.48f;
    private const float DefaultSeatedHeadDepthMeters = 0.55f;

    private const float RampUpSeconds = 0.15f;
    private const float GraceHoldSeconds = 0.25f;
    private const float RampDownSeconds = 0.35f;

    private const float MaxMinCutoff = 6.0f;
    private const float MinMinCutoff = 0.6f;
    private const float MaxBeta = 1.4f;
    private const float MinBeta = 0.08f;
    private const float DefaultDCutoff = 1.0f;
    private const float DepthSmoothFactor = 1.5f;

    private const float MinPacketIntervalSeconds = 1f / 120f;
    private const float MaxPacketIntervalSeconds = 1f / 10f;
    private const float DefaultPacketIntervalSeconds = 1f / 30f;
    private const float PacketIntervalEmaAlpha = 0.2f;

    private static readonly Vector3 RestThumbDirInPalm = Vector3.Normalize(new Vector3(0.72f, -0.48f, 0.50f));

    // Presence ramp state
    private readonly PresenceChannel _leftHandPresence = new();
    private readonly PresenceChannel _rightHandPresence = new();
    private readonly PresenceChannel _leftArmPresence = new();
    private readonly PresenceChannel _rightArmPresence = new();
    private readonly PresenceChannel _leftWristPresence = new();
    private readonly PresenceChannel _rightWristPresence = new();

    // Per-side One Euro filters
    private readonly HandFilter _leftHandFilter = new();
    private readonly HandFilter _rightHandFilter = new();
    private readonly ArmFilter _leftArmFilter = new();
    private readonly ArmFilter _rightArmFilter = new();

    // Packet interpolation state
    private long _lastProcessedTimestampTicks;
    private bool _hasPacket;
    private bool _hasPacketInterval;
    private float _estimatedPacketIntervalSeconds = DefaultPacketIntervalSeconds;
    private float _interpElapsedSeconds;
    private bool _hasInterpStart;
    private bool _lastDisplayedMatchesTarget = true;
    private HandPoseOutput _filteredUnmirrored = HandPoseOutput.Empty;
    private HandPoseOutput _interpFromUnmirrored = HandPoseOutput.Empty;
    private HandPoseOutput _lastDisplayedUnmirrored = HandPoseOutput.Empty;

    public void Reset()
    {
        _leftHandPresence.Reset();
        _rightHandPresence.Reset();
        _leftArmPresence.Reset();
        _rightArmPresence.Reset();
        _leftWristPresence.Reset();
        _rightWristPresence.Reset();

        _leftHandFilter.Reset();
        _rightHandFilter.Reset();
        _leftArmFilter.Reset();
        _rightArmFilter.Reset();

        _lastProcessedTimestampTicks = 0L;
        _hasPacket = false;
        _hasPacketInterval = false;
        _estimatedPacketIntervalSeconds = DefaultPacketIntervalSeconds;
        _interpElapsedSeconds = 0f;
        _hasInterpStart = false;
        _lastDisplayedMatchesTarget = true;
        _filteredUnmirrored = HandPoseOutput.Empty;
        _interpFromUnmirrored = HandPoseOutput.Empty;
        _lastDisplayedUnmirrored = HandPoseOutput.Empty;
    }

    public HandPoseOutput Process(
        HandTrackingSnapshot? hands,
        MacroSettings settings,
        float renderDeltaSeconds,
        bool isFaceTrackingLost)
    {
        ArgumentNullException.ThrowIfNull(settings);

        if (!settings.EnableHands)
        {
            if (_hasPacket || _lastDisplayedUnmirrored.HasAnyActive)
            {
                Reset();
            }

            return HandPoseOutput.Empty;
        }

        float safeRenderDelta = float.IsFinite(renderDeltaSeconds) && renderDeltaSeconds > 0f
            ? MathF.Min(renderDeltaSeconds, 0.25f)
            : 1f / 60f;

        bool hasHandData = !isFaceTrackingLost && hands is not null && hands.HasAnyHand;
        long packetTicks = hasHandData ? hands!.TimestampUtcTicks : 0L;
        bool isNewPacket = hasHandData && (!_hasPacket || packetTicks != _lastProcessedTimestampTicks);
        bool freezeLost = isFaceTrackingLost && settings.TrackingLostMode == TrackingLostMode.Freeze;

        float filterDelta = safeRenderDelta;
        if (isNewPacket)
        {
            if (_hasPacket && packetTicks > _lastProcessedTimestampTicks)
            {
                float dtPacket = (packetTicks - _lastProcessedTimestampTicks) / (float)TimeSpan.TicksPerSecond;
                if (float.IsFinite(dtPacket) && dtPacket > 1e-4f && dtPacket < 1.0f)
                {
                    filterDelta = MathF.Min(dtPacket, 0.25f);
                    float clampedInterval = Math.Clamp(dtPacket, MinPacketIntervalSeconds, MaxPacketIntervalSeconds);
                    if (!_hasPacketInterval)
                    {
                        _estimatedPacketIntervalSeconds = clampedInterval;
                        _hasPacketInterval = true;
                    }
                    else
                    {
                        _estimatedPacketIntervalSeconds = Lerp(_estimatedPacketIntervalSeconds, clampedInterval, PacketIntervalEmaAlpha);
                    }
                }
            }

            _lastProcessedTimestampTicks = packetTicks;
            _hasPacket = true;

            HandPoseOutput previousTarget = _filteredUnmirrored;
            _filteredUnmirrored = SolveAndFilterPacket(
                hands,
                settings,
                filterDelta,
                isTrackingLost: false);

            if (settings.HandSmoothing > 0f && previousTarget.HasAnyActive)
            {
                _interpFromUnmirrored = _lastDisplayedMatchesTarget ? previousTarget : _lastDisplayedUnmirrored;
                _interpElapsedSeconds = 0f;
                _hasInterpStart = true;
                _lastDisplayedMatchesTarget = false;
            }
            else
            {
                _hasInterpStart = false;
                _interpElapsedSeconds = _estimatedPacketIntervalSeconds;
                _lastDisplayedMatchesTarget = true;
            }
        }
        else if (!hasHandData || isFaceTrackingLost)
        {
            _filteredUnmirrored = SolveAndFilterPacket(
                hands: null,
                settings,
                safeRenderDelta,
                isTrackingLost: freezeLost);
            _hasInterpStart = false;
            _lastDisplayedMatchesTarget = true;
        }
        else
        {
            _interpElapsedSeconds += safeRenderDelta;
        }

        HandPoseOutput unmirrored;
        if (_hasInterpStart && settings.HandSmoothing > 0f && !isFaceTrackingLost)
        {
            float interval = Math.Clamp(_estimatedPacketIntervalSeconds, MinPacketIntervalSeconds, MaxPacketIntervalSeconds);
            float t = Math.Clamp(_interpElapsedSeconds / interval, 0f, 1f);
            if (t < 0.9999f)
            {
                unmirrored = InterpolateOutput(_interpFromUnmirrored, _filteredUnmirrored, t);
                _lastDisplayedMatchesTarget = false;
            }
            else
            {
                unmirrored = _filteredUnmirrored;
                _lastDisplayedMatchesTarget = true;
            }
        }
        else
        {
            unmirrored = _filteredUnmirrored;
            _lastDisplayedMatchesTarget = true;
        }

        if (!settings.EnableArmFollow)
        {
            unmirrored = unmirrored with
            {
                LeftArm = unmirrored.LeftArm with { ArmWeight = 0f },
                RightArm = unmirrored.RightArm with { ArmWeight = 0f },
            };
        }

        if (!settings.EnableWristRotation)
        {
            unmirrored = unmirrored with
            {
                LeftArm = unmirrored.LeftArm with { WristWeight = 0f, WristModelRotation = Quaternion.Identity },
                RightArm = unmirrored.RightArm with { WristWeight = 0f, WristModelRotation = Quaternion.Identity },
            };
        }

        bool anyActive =
            unmirrored.LeftArm.ArmWeight > 1e-4f
            || unmirrored.LeftArm.WristWeight > 1e-4f
            || unmirrored.RightArm.ArmWeight > 1e-4f
            || unmirrored.RightArm.WristWeight > 1e-4f
            || unmirrored.LeftHand.Weight > 1e-4f
            || unmirrored.RightHand.Weight > 1e-4f;

        unmirrored = unmirrored with { HasAnyActive = anyActive };
        _lastDisplayedUnmirrored = unmirrored;

        return settings.MirrorMode ? MirrorOutput(unmirrored) : unmirrored;
    }

    public static Vector3 MpToFfxiv(Vector3 mp)
    {
        return new Vector3(mp.X, -mp.Y, -mp.Z);
    }

    /// <summary>
    /// Converts a Unity left-handed quaternion (+X right, +Y up, +Z forward) into FFXIV right-handed
    /// coordinates (+X left, +Y up, +Z forward) by reflecting across the YZ plane (X -> -X).
    /// </summary>
    public static Quaternion UnityToFfxiv(Quaternion q)
    {
        Quaternion unit = QuaternionMath.Sanitize(q);
        return QuaternionMath.NormalizeHemisphere(new Quaternion(unit.X, -unit.Y, -unit.Z, unit.W));
    }

    public static Quaternion BuildLimbBasis(Vector3 dir, Vector3 refUp, bool isLeft)
    {
        if (!TryNormalize(dir, out Vector3 d))
        {
            return Quaternion.Identity;
        }

        Vector3 col0 = isLeft ? d : -d;
        Vector3 proj = refUp - (Vector3.Dot(refUp, col0) * col0);
        if (!TryNormalize(proj, out Vector3 col1))
        {
            Vector3 fallback = MathF.Abs(col0.Y) < 0.9f ? Vector3.UnitY : Vector3.UnitZ;
            proj = fallback - (Vector3.Dot(fallback, col0) * col0);
            if (!TryNormalize(proj, out col1))
            {
                return Quaternion.Identity;
            }
        }

        Vector3 col2 = Vector3.Cross(col0, col1);
        if (!TryNormalize(col2, out col2))
        {
            return Quaternion.Identity;
        }

        return MatrixToQuaternion(col0, col1, col2);
    }

    public static Quaternion FromToRotation(Vector3 from, Vector3 to)
    {
        if (!TryNormalize(from, out Vector3 f) || !TryNormalize(to, out Vector3 t))
        {
            return Quaternion.Identity;
        }

        float dot = Math.Clamp(Vector3.Dot(f, t), -1f, 1f);
        if (dot > 0.99999f)
        {
            return Quaternion.Identity;
        }

        if (dot < -0.99999f)
        {
            Vector3 ortho = MathF.Abs(f.X) < 0.9f ? Vector3.UnitX : Vector3.UnitY;
            Vector3 axis = Vector3.Normalize(Vector3.Cross(f, ortho));
            return Quaternion.Normalize(Quaternion.CreateFromAxisAngle(axis, MathF.PI));
        }

        Vector3 c = Vector3.Cross(f, t);
        var q = new Quaternion(c.X, c.Y, c.Z, 1f + dot);
        return EnsurePositiveW(SanitizeQuaternion(q));
    }

    /// <summary>
    /// Analytic law-of-cosines 2-bone arm IK solver scaling canonical human wrist offsets to the
    /// active skeleton's real <paramref name="upperArmLength"/> and <paramref name="forearmLength"/>.
    /// Produces canonical FFXIV model-space limb bases, clavicle assist delta, and forearm-clamped wrist target.
    /// </summary>
    public static void SolveTwoBoneArmIk(
        Vector3 shoulderPos,
        Vector3 chestHeadAnchor,
        float upperArmLength,
        float forearmLength,
        Quaternion stanceRotation,
        Vector3 wristOffsetFromHeadMeters,
        Quaternion desiredWristModelRot,
        bool isLeft,
        float armGain,
        out Quaternion clavicleDelta,
        out Quaternion upperArmModelRot,
        out Quaternion forearmModelRot,
        out Quaternion wristModelRot)
    {
        clavicleDelta = Quaternion.Identity;
        upperArmModelRot = Quaternion.Identity;
        forearmModelRot = Quaternion.Identity;
        wristModelRot = QuaternionMath.NormalizeHemisphere(desiredWristModelRot);

        float l1 = float.IsFinite(upperArmLength) && upperArmLength > 0.02f ? upperArmLength : 0.28f;
        float l2 = float.IsFinite(forearmLength) && forearmLength > 0.02f ? forearmLength : 0.26f;
        float totalLen = l1 + l2;
        if (!float.IsFinite(totalLen) || totalLen < 0.05f)
        {
            return;
        }

        float safeGain = float.IsFinite(armGain) ? Math.Clamp(armGain, 0f, 1.5f) : 1.0f;
        float scale = totalLen / CanonicalHumanArmLengthMeters;
        Quaternion safeStance = QuaternionMath.NormalizeHemisphere(stanceRotation);

        Vector3 safeOffset = IsFinite(wristOffsetFromHeadMeters) ? wristOffsetFromHeadMeters : Vector3.Zero;
        Vector3 targetWrist = chestHeadAnchor + Vector3.Transform(safeOffset * scale, safeStance);

        Vector3 toWrist = targetWrist - shoulderPos;
        float rawDist = toWrist.Length();
        if (!float.IsFinite(rawDist) || rawDist < 1e-4f)
        {
            Vector3 fallbackDir = Vector3.Normalize(Vector3.Transform(new Vector3(isLeft ? 0.5f : -0.5f, -0.7f, 0.5f), safeStance));
            toWrist = fallbackDir * (totalLen * 0.5f);
            rawDist = toWrist.Length();
        }

        Vector3 u = toWrist / rawDist;
        float minDist = MathF.Max(MathF.Abs(l1 - l2) + 0.02f, totalLen * MinArmReachFraction);
        float maxDist = totalLen * MaxArmReachFraction;
        if (minDist >= maxDist)
        {
            minDist = MathF.Max(0.01f, maxDist * 0.5f);
        }

        float d = Math.Clamp(rawDist, minDist, maxDist);

        float cosAlpha = Math.Clamp(((l1 * l1) + (d * d) - (l2 * l2)) / (2f * l1 * d), -1f, 1f);
        float sinAlpha = MathF.Sqrt(MathF.Max(0f, 1f - (cosAlpha * cosAlpha)));

        // Ergonomic downward, outward, slightly backward elbow pole vector.
        Vector3 rawPole = Vector3.Transform(new Vector3(isLeft ? 0.35f : -0.35f, -0.85f, -0.35f), safeStance);
        Vector3 poleProj = rawPole - (Vector3.Dot(rawPole, u) * u);
        if (!TryNormalize(poleProj, out Vector3 poleOrtho))
        {
            Vector3 fallbackPole = MathF.Abs(u.Y) < 0.9f ? Vector3.UnitY : Vector3.UnitZ;
            poleProj = fallbackPole - (Vector3.Dot(fallbackPole, u) * u);
            if (!TryNormalize(poleProj, out poleOrtho))
            {
                poleOrtho = Vector3.UnitX;
            }
        }

        Vector3 elbowPos = shoulderPos + (l1 * cosAlpha * u) + (l1 * sinAlpha * poleOrtho);
        Vector3 clampedWristPos = shoulderPos + (d * u);

        if (!TryNormalize(elbowPos - shoulderPos, out Vector3 dirUpper)
            || !TryNormalize(clampedWristPos - elbowPos, out Vector3 dirForearm))
        {
            return;
        }

        // Convert directions back to stance-neutral frame for swing/twist clamping & clavicle assist.
        Quaternion invStance = Quaternion.Conjugate(safeStance);
        Vector3 localUpper = Vector3.Transform(dirUpper, invStance);
        Vector3 localForearm = Vector3.Transform(dirForearm, invStance);

        float sideSign = isLeft ? 1f : -1f;
        Vector3 restDir = isLeft ? Vector3.UnitX : -Vector3.UnitX;
        Quaternion swingOnly = FromToRotation(restDir, localUpper);

        Vector3 elbowRefUp = Vector3.Cross(localForearm, localUpper);
        if (sideSign < 0f)
        {
            elbowRefUp = -elbowRefUp;
        }

        Vector3 upperUp = Vector3.Transform(Vector3.UnitY, swingOnly);
        if (TryNormalize(elbowRefUp, out Vector3 bendUp))
        {
            Vector3 projBend = bendUp - (Vector3.Dot(bendUp, localUpper) * localUpper);
            if (TryNormalize(projBend, out projBend))
            {
                float bendFactor = SmoothStep(0.08f, 0.35f, Vector3.Cross(localUpper, localForearm).Length());
                Vector3 blended = Vector3.Lerp(upperUp, projBend, bendFactor * 0.7f);
                if (TryNormalize(blended, out blended))
                {
                    upperUp = blended;
                }
            }
        }

        upperArmModelRot = BuildLimbBasis(localUpper, upperUp, isLeft);
        upperArmModelRot = ClampAxialTwist(swingOnly, upperArmModelRot, localUpper, HumeralTwistMaxRad);

        float clavRoll = sideSign * Math.Clamp(localUpper.Y, 0f, 1f) * ClavicleRollMaxRad * safeGain;
        float clavYaw = -sideSign * Math.Clamp(localUpper.Z, 0f, 1f) * ClavicleYawMaxRad * safeGain;
        clavicleDelta = EnsurePositiveW(SanitizeQuaternion(Quaternion.CreateFromYawPitchRoll(clavYaw, 0f, clavRoll)));

        forearmModelRot = EnsurePositiveW(SanitizeQuaternion(FromToRotation(localUpper, localForearm) * upperArmModelRot));

        // Share 50% of palm dorsal twist onto the forearm (radius/ulna pronation/supination).
        Vector3 palmBack = Vector3.Transform(Vector3.UnitY, wristModelRot);
        Vector3 baseForearmUp = Vector3.Transform(Vector3.UnitY, forearmModelRot);
        float twist = SignedAngleAroundAxis(baseForearmUp, palmBack, localForearm);
        if (float.IsFinite(twist))
        {
            float clampedTwist = Math.Clamp(twist, -ForearmTwistMaxRad, ForearmTwistMaxRad) * ForearmTwistShare;
            forearmModelRot = EnsurePositiveW(SanitizeQuaternion(Quaternion.CreateFromAxisAngle(localForearm, clampedTwist) * forearmModelRot));
        }

        wristModelRot = ClampRelativeAngle(forearmModelRot, wristModelRot, WristMaxDeviationRad);
    }

    public static Quaternion ClampRelativeAngle(Quaternion reference, Quaternion target, float maxAngleRad)
    {
        Quaternion rel = SanitizeQuaternion(Quaternion.Conjugate(reference) * target);
        Vector3 rotVec = QuaternionMath.QuaternionToRotationVector(rel);
        float angle = rotVec.Length();
        if (!float.IsFinite(angle) || angle <= maxAngleRad)
        {
            return EnsurePositiveW(SanitizeQuaternion(target));
        }

        Quaternion clampedRel = QuaternionMath.RotationVectorToQuaternion(rotVec * (maxAngleRad / angle));
        return EnsurePositiveW(SanitizeQuaternion(reference * clampedRel));
    }

    public static HandPoseOutput MirrorOutput(HandPoseOutput input)
    {
        ArgumentNullException.ThrowIfNull(input);
        if (!input.HasAnyActive)
        {
            return HandPoseOutput.Empty;
        }

        return new HandPoseOutput(
            HasAnyActive: input.HasAnyActive,
            LeftArm: MirrorArm(input.RightArm),
            RightArm: MirrorArm(input.LeftArm),
            LeftHand: input.RightHand,
            RightHand: input.LeftHand);
    }

    private HandPoseOutput SolveAndFilterPacket(
        HandTrackingSnapshot? hands,
        MacroSettings settings,
        float filterDelta,
        bool isTrackingLost)
    {
        float safeSmoothing = float.IsFinite(settings.HandSmoothing) ? Math.Clamp(settings.HandSmoothing, 0f, 1f) : 0f;
        float minCutoff = MaxMinCutoff * MathF.Pow(MinMinCutoff / MaxMinCutoff, safeSmoothing);
        float beta = MaxBeta * MathF.Pow(MinBeta / MaxBeta, safeSmoothing);
        bool bypassFilter = safeSmoothing <= 0f;

        float depthMinCutoff = MathF.Max(minCutoff / DepthSmoothFactor, 0.25f);
        float depthBeta = beta / DepthSmoothFactor;

        FaceAnchorMetadata faceAnchor = hands?.FaceAnchor ?? FaceAnchorMetadata.Invalid;

        (ArmIkTarget leftArm, HandPoseTarget leftHand) = SolveSide(
            hands?.LeftHand,
            hands?.VmcLeftHand,
            faceAnchor,
            isLeft: true,
            settings,
            _leftArmPresence,
            _leftWristPresence,
            _leftHandPresence,
            _leftArmFilter,
            _leftHandFilter,
            minCutoff,
            beta,
            depthMinCutoff,
            depthBeta,
            bypassFilter,
            filterDelta,
            isTrackingLost);

        (ArmIkTarget rightArm, HandPoseTarget rightHand) = SolveSide(
            hands?.RightHand,
            hands?.VmcRightHand,
            faceAnchor,
            isLeft: false,
            settings,
            _rightArmPresence,
            _rightWristPresence,
            _rightHandPresence,
            _rightArmFilter,
            _rightHandFilter,
            minCutoff,
            beta,
            depthMinCutoff,
            depthBeta,
            bypassFilter,
            filterDelta,
            isTrackingLost);

        bool hasAny =
            leftArm.ArmWeight > 1e-4f
            || leftArm.WristWeight > 1e-4f
            || rightArm.ArmWeight > 1e-4f
            || rightArm.WristWeight > 1e-4f
            || leftHand.Weight > 1e-4f
            || rightHand.Weight > 1e-4f;

        return new HandPoseOutput(hasAny, leftArm, rightArm, leftHand, rightHand);
    }

    private static (ArmIkTarget Arm, HandPoseTarget Hand) SolveSide(
        SingleHandFrame? mpHand,
        VmcHandSideData? vmcHand,
        FaceAnchorMetadata faceAnchor,
        bool isLeft,
        MacroSettings settings,
        PresenceChannel armPresence,
        PresenceChannel wristPresence,
        PresenceChannel handPresence,
        ArmFilter armFilter,
        HandFilter handFilter,
        float minCutoff,
        float beta,
        float depthMinCutoff,
        float depthBeta,
        bool bypassFilter,
        float filterDelta,
        bool isTrackingLost)
    {
        bool useVmc = mpHand is null && vmcHand is not null && vmcHand.HasAnyBone;

        bool handVisible = false;
        bool wristVisible = false;
        bool armVisible = false;
        bool useDirectArmRotations = false;

        HandPoseTarget rawHand = HandPoseTarget.Empty;
        Vector3 rawWristOffset = Vector3.Zero;
        Quaternion rawClavicle = Quaternion.Identity;
        Quaternion rawUpper = Quaternion.Identity;
        Quaternion rawForearm = Quaternion.Identity;
        Quaternion rawWrist = Quaternion.Identity;

        if (mpHand is not null)
        {
            handVisible = TrySolveMediaPipeHandFingers(mpHand.WorldLandmarks, isLeft, settings.HandsGain, out rawHand);
            if (settings.EnableWristRotation && TryComputeMediaPipeHandFrame(mpHand.WorldLandmarks, isLeft, out Vector3 handOut, out Vector3 palmBack))
            {
                wristVisible = true;
                rawWrist = BuildLimbBasis(handOut, palmBack, isLeft);
            }

            if (settings.EnableArmFollow && TryComputeWristOffsetFromHead(mpHand, faceAnchor, out Vector3 offsetMeters))
            {
                armVisible = true;
                rawWristOffset = offsetMeters;
            }
        }
        else if (useVmc && vmcHand is not null)
        {
            if (vmcHand.HasAnyFingerBone)
            {
                handVisible = true;
                rawHand = SolveVmcHandFingers(vmcHand, isLeft, settings.HandsGain);
            }

            if (settings.EnableArmFollow && vmcHand.HasAnyArmBone)
            {
                armVisible = true;
                useDirectArmRotations = true;
                rawUpper = vmcHand.UpperArm ?? Quaternion.Identity;
                rawForearm = vmcHand.LowerArm.HasValue
                    ? EnsurePositiveW(SanitizeQuaternion(rawUpper * vmcHand.LowerArm.Value))
                    : rawUpper;
                if (settings.EnableWristRotation && vmcHand.Hand.HasValue)
                {
                    wristVisible = true;
                    rawWrist = EnsurePositiveW(SanitizeQuaternion(rawForearm * vmcHand.Hand.Value));
                }
            }
            else if (settings.EnableWristRotation && vmcHand.Hand.HasValue)
            {
                wristVisible = true;
                rawWrist = EnsurePositiveW(SanitizeQuaternion(vmcHand.Hand.Value));
            }
        }

        float wHand = handPresence.Step(handVisible, filterDelta, isTrackingLost);
        float wWrist = wristPresence.Step(wristVisible, filterDelta, isTrackingLost);
        float wArm = armPresence.Step(armVisible, filterDelta, isTrackingLost);

        HandPoseTarget filteredHand = handVisible
            ? (bypassFilter
                ? handFilter.Bypass(rawHand)
                : handFilter.Filter(rawHand, minCutoff, beta, DefaultDCutoff, filterDelta))
            : handFilter.Last;
        filteredHand = filteredHand with { Weight = wHand };

        Vector3 filteredOffset = armVisible && !useDirectArmRotations
            ? (bypassFilter
                ? armFilter.Offset.Bypass(rawWristOffset)
                : armFilter.Offset.Filter(rawWristOffset, minCutoff, beta, depthMinCutoff, depthBeta, DefaultDCutoff, filterDelta))
            : armFilter.Offset.Last;

        Quaternion filteredClav = armVisible && useDirectArmRotations
            ? (bypassFilter ? armFilter.Clav.Bypass(rawClavicle) : armFilter.Clav.Filter(rawClavicle, minCutoff, beta, DefaultDCutoff, filterDelta))
            : armFilter.Clav.LastOrIdentity;

        Quaternion filteredUpper = armVisible && useDirectArmRotations
            ? (bypassFilter ? armFilter.Upper.Bypass(rawUpper) : armFilter.Upper.Filter(rawUpper, minCutoff, beta, DefaultDCutoff, filterDelta))
            : armFilter.Upper.LastOrIdentity;

        Quaternion filteredForearm = armVisible && useDirectArmRotations
            ? (bypassFilter ? armFilter.Forearm.Bypass(rawForearm) : armFilter.Forearm.Filter(rawForearm, minCutoff, beta, DefaultDCutoff, filterDelta))
            : armFilter.Forearm.LastOrIdentity;

        Quaternion filteredWrist = wristVisible
            ? (bypassFilter ? armFilter.Wrist.Bypass(rawWrist) : armFilter.Wrist.Filter(rawWrist, minCutoff, beta, DefaultDCutoff, filterDelta))
            : armFilter.Wrist.LastOrIdentity;

        bool effectiveDirect = armVisible ? useDirectArmRotations : armFilter.LastUseDirect;
        armFilter.LastUseDirect = effectiveDirect;

        ArmIkTarget armTarget = new(
            ArmWeight: wArm,
            UseDirectArmRotations: effectiveDirect,
            WristOffsetFromHeadMeters: filteredOffset,
            ClavicleDelta: filteredClav,
            UpperArmModelRotation: filteredUpper,
            ForearmModelRotation: filteredForearm,
            WristWeight: wWrist,
            WristModelRotation: filteredWrist);

        return (armTarget, filteredHand);
    }

    private static bool TryComputeWristOffsetFromHead(
        SingleHandFrame hand,
        FaceAnchorMetadata faceAnchor,
        out Vector3 offsetMeters)
    {
        offsetMeters = Vector3.Zero;
        if (!float.IsFinite(hand.WristImageNorm.X) || !float.IsFinite(hand.WristImageNorm.Y))
        {
            return false;
        }

        float handDepth = float.IsFinite(hand.DepthMeters) && hand.DepthMeters > 0.1f
            ? hand.DepthMeters
            : DefaultSeatedHeadDepthMeters - 0.18f;

        float fx;
        float aspect;
        Vector3 headCam;
        if (faceAnchor.IsValid
            && faceAnchor.ImageWidth > 1
            && faceAnchor.ImageHeight > 1
            && float.IsFinite(faceAnchor.FocalLengthPixels)
            && faceAnchor.FocalLengthPixels > 1f
            && IsFinite(faceAnchor.HeadPositionMeters)
            && faceAnchor.HeadPositionMeters.Z > 0.1f)
        {
            fx = faceAnchor.FocalLengthPixels;
            aspect = faceAnchor.ImageWidth / (float)faceAnchor.ImageHeight;
            headCam = faceAnchor.HeadPositionMeters;
        }
        else
        {
            fx = 640f;
            aspect = 16f / 9f;
            headCam = new Vector3(0f, 0f, DefaultSeatedHeadDepthMeters);
        }

        // Convert normalized image coords (0..1) into pixel offsets from image center.
        float wPx = faceAnchor.ImageWidth > 1 ? faceAnchor.ImageWidth : 640f;
        float hPx = faceAnchor.ImageHeight > 1 ? faceAnchor.ImageHeight : (wPx / aspect);
        float px = (hand.WristImageNorm.X - 0.5f) * wPx;
        float py = (hand.WristImageNorm.Y - 0.5f) * hPx;

        // OpenGL camera coords (+X subject left / viewer right, +Y up, +Z toward camera).
        // Image +Y is down, so flip Y sign when unprojecting.
        float xHand = (px * handDepth) / fx;
        float yHand = (-py * handDepth) / fx;
        float dx = xHand - headCam.X;
        float dy = yHand - headCam.Y;
        // Hand closer to camera (smaller handDepth) => forward (+Z) offset in front of head.
        float dz = headCam.Z - handDepth;

        offsetMeters = new Vector3(
            Math.Clamp(dx, WristOffsetMinX, WristOffsetMaxX),
            Math.Clamp(dy, WristOffsetMinY, WristOffsetMaxY),
            Math.Clamp(dz, WristOffsetMinZ, WristOffsetMaxZ));
        return true;
    }

    private static bool TrySolveMediaPipeHandFingers(
        ReadOnlySpan<Vector3> mpLm,
        bool isLeft,
        float handsGain,
        out HandPoseTarget target)
    {
        target = HandPoseTarget.Empty;
        if (mpLm.Length < SingleHandFrame.LandmarkCount)
        {
            return false;
        }

        Span<Vector3> lm = stackalloc Vector3[SingleHandFrame.LandmarkCount];
        for (int i = 0; i < SingleHandFrame.LandmarkCount; i++)
        {
            lm[i] = MpToFfxiv(mpLm[i]);
        }

        if (!TryNormalize(lm[9] - lm[0], out Vector3 uOut))
        {
            return false;
        }

        Vector3 radial = lm[5] - lm[17];
        Vector3 rawBack = isLeft ? Vector3.Cross(radial, uOut) : Vector3.Cross(uOut, radial);
        if (!TryNormalize(rawBack, out Vector3 uBack))
        {
            return false;
        }

        Vector3 rawThumb = isLeft ? Vector3.Cross(uOut, uBack) : Vector3.Cross(uBack, uOut);
        if (!TryNormalize(rawThumb, out Vector3 uThumb))
        {
            return false;
        }

        FingerCurlTarget index = SolveFinger(lm, 5, 6, 7, 8, uOut, uBack, uThumb, IndexRestFanRad, handsGain);
        FingerCurlTarget middle = SolveFinger(lm, 9, 10, 11, 12, uOut, uBack, uThumb, MiddleRestFanRad, handsGain);
        FingerCurlTarget ring = SolveFinger(lm, 13, 14, 15, 16, uOut, uBack, uThumb, RingRestFanRad, handsGain);
        FingerCurlTarget pinky = SolveFinger(lm, 17, 18, 19, 20, uOut, uBack, uThumb, PinkyRestFanRad, handsGain);

        Vector3 thumbDir = RestThumbDirInPalm;
        if (TryNormalize(lm[3] - lm[1], out Vector3 t1))
        {
            Vector3 measuredPalm = new(Vector3.Dot(t1, uOut), Vector3.Dot(t1, uBack), Vector3.Dot(t1, uThumb));
            if (TryNormalize(measuredPalm, out Vector3 measuredNorm))
            {
                Vector3 clamped = ClampDirectionAngle(RestThumbDirInPalm, measuredNorm, ThumbMaxDeviationRad);
                Vector3 scaled = Vector3.Lerp(RestThumbDirInPalm, clamped, Math.Clamp(handsGain, 0f, 1.5f));
                if (TryNormalize(scaled, out Vector3 scaledNorm))
                {
                    thumbDir = ClampDirectionAngle(RestThumbDirInPalm, scaledNorm, ThumbMaxDeviationRad);
                }
            }
        }

        float thumbDistalCurl = 0f;
        if (TryNormalize(lm[3] - lm[2], out Vector3 thProx) && TryNormalize(lm[4] - lm[3], out Vector3 thDist))
        {
            thumbDistalCurl = Math.Clamp(AngleBetween(thProx, thDist) * handsGain, 0f, DipCurlMaxRad);
        }

        target = new HandPoseTarget(1f, thumbDir, thumbDistalCurl, index, middle, ring, pinky);
        return true;
    }

    private static HandPoseTarget SolveVmcHandFingers(VmcHandSideData vmc, bool isLeft, float handsGain)
    {
        FingerCurlTarget index = SolveVmcFinger(vmc.IndexProximal, vmc.IndexIntermediate, vmc.IndexDistal, isLeft, handsGain);
        FingerCurlTarget middle = SolveVmcFinger(vmc.MiddleProximal, vmc.MiddleIntermediate, vmc.MiddleDistal, isLeft, handsGain);
        FingerCurlTarget ring = SolveVmcFinger(vmc.RingProximal, vmc.RingIntermediate, vmc.RingDistal, isLeft, handsGain);
        FingerCurlTarget pinky = SolveVmcFinger(vmc.LittleProximal, vmc.LittleIntermediate, vmc.LittleDistal, isLeft, handsGain);

        Vector3 thumbDir = RestThumbDirInPalm;
        if (vmc.ThumbProximal.HasValue)
        {
            Vector3 rotated = Vector3.Transform(RestThumbDirInPalm, SanitizeQuaternion(vmc.ThumbProximal.Value));
            if (TryNormalize(rotated, out Vector3 rotatedNorm))
            {
                Vector3 clamped = ClampDirectionAngle(RestThumbDirInPalm, rotatedNorm, ThumbMaxDeviationRad);
                Vector3 scaled = Vector3.Lerp(RestThumbDirInPalm, clamped, Math.Clamp(handsGain, 0f, 1.5f));
                if (TryNormalize(scaled, out Vector3 scaledNorm))
                {
                    thumbDir = ClampDirectionAngle(RestThumbDirInPalm, scaledNorm, ThumbMaxDeviationRad);
                }
            }
        }

        float thumbDistal = 0f;
        if (vmc.ThumbIntermediate.HasValue)
        {
            thumbDistal += ExtractSegmentCurlRad(vmc.ThumbIntermediate.Value, isLeft) * handsGain;
        }

        if (vmc.ThumbDistal.HasValue)
        {
            thumbDistal += 0.5f * ExtractSegmentCurlRad(vmc.ThumbDistal.Value, isLeft) * handsGain;
        }

        thumbDistal = Math.Clamp(thumbDistal, 0f, DipCurlMaxRad);
        return new HandPoseTarget(1f, thumbDir, thumbDistal, index, middle, ring, pinky);
    }

    private static FingerCurlTarget SolveVmcFinger(
        Quaternion? proximal,
        Quaternion? intermediate,
        Quaternion? distal,
        bool isLeft,
        float handsGain)
    {
        float mcpCurl = 0f;
        float mcpSplay = 0f;
        if (proximal.HasValue)
        {
            Vector3 restOut = isLeft ? Vector3.UnitX : -Vector3.UnitX;
            Vector3 dir = Vector3.Transform(restOut, SanitizeQuaternion(proximal.Value));
            float outComp = isLeft ? dir.X : -dir.X;
            float backComp = dir.Y;
            float thumbComp = dir.Z;

            mcpCurl = Math.Clamp(MathF.Atan2(-backComp, MathF.Max(outComp, 0.05f)) * handsGain, McpCurlMinRad, McpCurlMaxRad);
            float planeMag = MathF.Sqrt((outComp * outComp) + (backComp * backComp));
            float splay = MathF.Atan2(thumbComp, MathF.Max(planeMag, 1e-4f));
            float splayDamp = 1f - (0.7f * Math.Clamp(mcpCurl / (70f * DegToRad), 0f, 1f));
            mcpSplay = Math.Clamp(splay * handsGain * splayDamp, -McpSplayMaxRad, McpSplayMaxRad);
        }

        float pipCurl = intermediate.HasValue
            ? Math.Clamp(ExtractSegmentCurlRad(intermediate.Value, isLeft) * handsGain, 0f, PipCurlMaxRad)
            : 0f;
        float dipCurl = distal.HasValue
            ? Math.Clamp(ExtractSegmentCurlRad(distal.Value, isLeft) * handsGain, 0f, DipCurlMaxRad)
            : 0f;

        return new FingerCurlTarget(mcpCurl, mcpSplay, pipCurl, dipCurl);
    }

    private static float ExtractSegmentCurlRad(Quaternion localRot, bool isLeft)
    {
        Vector3 restOut = isLeft ? Vector3.UnitX : -Vector3.UnitX;
        Vector3 dir = Vector3.Transform(restOut, SanitizeQuaternion(localRot));
        float outComp = isLeft ? dir.X : -dir.X;
        float backComp = dir.Y;
        return MathF.Max(0f, MathF.Atan2(-backComp, MathF.Max(outComp, 0.05f)));
    }

    private static FingerCurlTarget SolveFinger(
        ReadOnlySpan<Vector3> lm,
        int mcpIdx,
        int pipIdx,
        int dipIdx,
        int tipIdx,
        Vector3 uOut,
        Vector3 uBack,
        Vector3 uThumb,
        float restFanOffsetRad,
        float handsGain)
    {
        if (!TryNormalize(lm[pipIdx] - lm[mcpIdx], out Vector3 v1))
        {
            return FingerCurlTarget.Zero;
        }

        float out1 = Vector3.Dot(v1, uOut);
        float back1 = Vector3.Dot(v1, uBack);
        float thumb1 = Vector3.Dot(v1, uThumb);

        float mcpCurl = Math.Clamp(MathF.Atan2(-back1, MathF.Max(out1, 0.05f)) * handsGain, McpCurlMinRad, McpCurlMaxRad);
        float planeMag = MathF.Sqrt((out1 * out1) + (back1 * back1));
        float rawSplay = MathF.Atan2(thumb1, MathF.Max(planeMag, 1e-4f)) - restFanOffsetRad;
        float splayDamp = 1f - (0.7f * Math.Clamp(mcpCurl / (70f * DegToRad), 0f, 1f));
        float mcpSplay = Math.Clamp(rawSplay * handsGain * splayDamp, -McpSplayMaxRad, McpSplayMaxRad);

        float pipCurl = 0f;
        float dipCurl = 0f;
        bool hasV2 = TryNormalize(lm[dipIdx] - lm[pipIdx], out Vector3 v2);
        if (hasV2)
        {
            pipCurl = Math.Clamp(AngleBetween(v1, v2) * handsGain, 0f, PipCurlMaxRad);
            if (TryNormalize(lm[tipIdx] - lm[dipIdx], out Vector3 v3))
            {
                dipCurl = Math.Clamp(AngleBetween(v2, v3) * handsGain, 0f, DipCurlMaxRad);
            }
        }

        return new FingerCurlTarget(mcpCurl, mcpSplay, pipCurl, dipCurl);
    }

    private static bool TryComputeMediaPipeHandFrame(
        ReadOnlySpan<Vector3> mpLm,
        bool isLeft,
        out Vector3 handOut,
        out Vector3 palmBack)
    {
        handOut = Vector3.Zero;
        palmBack = Vector3.Zero;

        if (mpLm.Length < SingleHandFrame.LandmarkCount)
        {
            return false;
        }

        Vector3 w = MpToFfxiv(mpLm[0]);
        Vector3 iMcp = MpToFfxiv(mpLm[5]);
        Vector3 mMcp = MpToFfxiv(mpLm[9]);
        Vector3 pMcp = MpToFfxiv(mpLm[17]);

        Vector3 mcpCenter = (iMcp + mMcp + pMcp) / 3f;
        if (!TryNormalize(mcpCenter - w, out handOut))
        {
            return false;
        }

        Vector3 radial = iMcp - pMcp;
        Vector3 rawBack = isLeft ? Vector3.Cross(radial, handOut) : Vector3.Cross(handOut, radial);
        return TryNormalize(rawBack, out palmBack);
    }

    private static ArmIkTarget MirrorArm(ArmIkTarget src)
    {
        return new ArmIkTarget(
            ArmWeight: src.ArmWeight,
            UseDirectArmRotations: src.UseDirectArmRotations,
            WristOffsetFromHeadMeters: new Vector3(-src.WristOffsetFromHeadMeters.X, src.WristOffsetFromHeadMeters.Y, src.WristOffsetFromHeadMeters.Z),
            ClavicleDelta: TrackingPipeline.MirrorQuaternion(src.ClavicleDelta),
            UpperArmModelRotation: TrackingPipeline.MirrorQuaternion(src.UpperArmModelRotation),
            ForearmModelRotation: TrackingPipeline.MirrorQuaternion(src.ForearmModelRotation),
            WristWeight: src.WristWeight,
            WristModelRotation: TrackingPipeline.MirrorQuaternion(src.WristModelRotation));
    }

    private static HandPoseOutput InterpolateOutput(HandPoseOutput a, HandPoseOutput b, float t)
    {
        return new HandPoseOutput(
            b.HasAnyActive || a.HasAnyActive,
            InterpolateArm(a.LeftArm, b.LeftArm, t),
            InterpolateArm(a.RightArm, b.RightArm, t),
            InterpolateHand(a.LeftHand, b.LeftHand, t),
            InterpolateHand(a.RightHand, b.RightHand, t));
    }

    private static ArmIkTarget InterpolateArm(ArmIkTarget a, ArmIkTarget b, float t)
    {
        return new ArmIkTarget(
            ArmWeight: Lerp(a.ArmWeight, b.ArmWeight, t),
            UseDirectArmRotations: b.UseDirectArmRotations,
            WristOffsetFromHeadMeters: Vector3.Lerp(a.WristOffsetFromHeadMeters, b.WristOffsetFromHeadMeters, t),
            ClavicleDelta: SlerpShortest(a.ClavicleDelta, b.ClavicleDelta, t),
            UpperArmModelRotation: SlerpShortest(a.UpperArmModelRotation, b.UpperArmModelRotation, t),
            ForearmModelRotation: SlerpShortest(a.ForearmModelRotation, b.ForearmModelRotation, t),
            WristWeight: Lerp(a.WristWeight, b.WristWeight, t),
            WristModelRotation: SlerpShortest(a.WristModelRotation, b.WristModelRotation, t));
    }

    private static HandPoseTarget InterpolateHand(HandPoseTarget a, HandPoseTarget b, float t)
    {
        Vector3 dir = Vector3.Lerp(a.ThumbDirInPalm, b.ThumbDirInPalm, t);
        if (!TryNormalize(dir, out dir))
        {
            dir = RestThumbDirInPalm;
        }

        return new HandPoseTarget(
            Lerp(a.Weight, b.Weight, t),
            dir,
            Lerp(a.ThumbDistalCurlRad, b.ThumbDistalCurlRad, t),
            InterpolateFinger(a.Index, b.Index, t),
            InterpolateFinger(a.Middle, b.Middle, t),
            InterpolateFinger(a.Ring, b.Ring, t),
            InterpolateFinger(a.Pinky, b.Pinky, t));
    }

    private static FingerCurlTarget InterpolateFinger(FingerCurlTarget a, FingerCurlTarget b, float t)
    {
        return new FingerCurlTarget(
            Lerp(a.McpCurlRad, b.McpCurlRad, t),
            Lerp(a.McpSplayRad, b.McpSplayRad, t),
            Lerp(a.PipCurlRad, b.PipCurlRad, t),
            Lerp(a.DipCurlRad, b.DipCurlRad, t));
    }

    private static Quaternion ClampAxialTwist(Quaternion swingOnly, Quaternion target, Vector3 axis, float maxTwistRad)
    {
        Vector3 upRef = Vector3.Transform(Vector3.UnitY, swingOnly);
        Vector3 upTarget = Vector3.Transform(Vector3.UnitY, target);
        float twist = SignedAngleAroundAxis(upRef, upTarget, axis);
        if (!float.IsFinite(twist) || MathF.Abs(twist) <= maxTwistRad)
        {
            return target;
        }

        float clamped = Math.Clamp(twist, -maxTwistRad, maxTwistRad);
        return EnsurePositiveW(SanitizeQuaternion(Quaternion.CreateFromAxisAngle(axis, clamped) * swingOnly));
    }

    private static Vector3 ClampDirectionAngle(Vector3 restDir, Vector3 targetDir, float maxAngleRad)
    {
        float dot = Math.Clamp(Vector3.Dot(restDir, targetDir), -1f, 1f);
        float angle = MathF.Acos(dot);
        if (!float.IsFinite(angle) || angle <= maxAngleRad)
        {
            return targetDir;
        }

        Quaternion q = FromToRotation(restDir, targetDir);
        Quaternion clamped = Quaternion.Slerp(Quaternion.Identity, q, maxAngleRad / angle);
        return Vector3.Normalize(Vector3.Transform(restDir, clamped));
    }

    private static float SignedAngleAroundAxis(Vector3 from, Vector3 to, Vector3 axis)
    {
        if (!TryNormalize(axis, out Vector3 a))
        {
            return 0f;
        }

        Vector3 pFrom = from - (Vector3.Dot(from, a) * a);
        Vector3 pTo = to - (Vector3.Dot(to, a) * a);
        if (!TryNormalize(pFrom, out pFrom) || !TryNormalize(pTo, out pTo))
        {
            return 0f;
        }

        float cos = Math.Clamp(Vector3.Dot(pFrom, pTo), -1f, 1f);
        float sin = Vector3.Dot(Vector3.Cross(pFrom, pTo), a);
        return MathF.Atan2(sin, cos);
    }

    private static float AngleBetween(Vector3 a, Vector3 b)
    {
        return MathF.Acos(Math.Clamp(Vector3.Dot(a, b), -1f, 1f));
    }

    private static float SmoothStep(float edge0, float edge1, float x)
    {
        float t = Math.Clamp((x - edge0) / (edge1 - edge0), 0f, 1f);
        return t * t * (3f - (2f * t));
    }

    private static float Lerp(float a, float b, float t)
    {
        return a + ((b - a) * t);
    }

    private static Quaternion SlerpShortest(Quaternion a, Quaternion b, float t)
    {
        Quaternion target = Quaternion.Dot(a, b) < 0f
            ? new Quaternion(-b.X, -b.Y, -b.Z, -b.W)
            : b;
        return EnsurePositiveW(SanitizeQuaternion(Quaternion.Slerp(a, target, t)));
    }

    private static bool IsFinite(Vector3 v)
    {
        return float.IsFinite(v.X) && float.IsFinite(v.Y) && float.IsFinite(v.Z);
    }

    private static bool TryNormalize(Vector3 v, out Vector3 normalized)
    {
        if (!IsFinite(v))
        {
            normalized = Vector3.Zero;
            return false;
        }

        float lenSq = v.LengthSquared();
        if (!float.IsFinite(lenSq) || lenSq < MinVecLenSq)
        {
            normalized = Vector3.Zero;
            return false;
        }

        normalized = v / MathF.Sqrt(lenSq);
        return true;
    }

    private static Quaternion MatrixToQuaternion(Vector3 col0, Vector3 col1, Vector3 col2)
    {
        float m00 = col0.X, m10 = col0.Y, m20 = col0.Z;
        float m01 = col1.X, m11 = col1.Y, m21 = col1.Z;
        float m02 = col2.X, m12 = col2.Y, m22 = col2.Z;

        float trace = m00 + m11 + m22;
        float x, y, z, w;
        if (trace > 0f)
        {
            float s = MathF.Sqrt(trace + 1f) * 2f;
            w = 0.25f * s;
            x = (m21 - m12) / s;
            y = (m02 - m20) / s;
            z = (m10 - m01) / s;
        }
        else if (m00 > m11 && m00 > m22)
        {
            float s = MathF.Sqrt(1f + m00 - m11 - m22) * 2f;
            w = (m21 - m12) / s;
            x = 0.25f * s;
            y = (m01 + m10) / s;
            z = (m02 + m20) / s;
        }
        else if (m11 > m22)
        {
            float s = MathF.Sqrt(1f + m11 - m00 - m22) * 2f;
            w = (m02 - m20) / s;
            x = (m01 + m10) / s;
            y = 0.25f * s;
            z = (m12 + m21) / s;
        }
        else
        {
            float s = MathF.Sqrt(1f + m22 - m00 - m11) * 2f;
            w = (m10 - m01) / s;
            x = (m02 + m20) / s;
            y = (m12 + m21) / s;
            z = 0.25f * s;
        }

        return EnsurePositiveW(SanitizeQuaternion(new Quaternion(x, y, z, w)));
    }

    private static Quaternion SanitizeQuaternion(Quaternion q)
    {
        if (!float.IsFinite(q.X) || !float.IsFinite(q.Y) || !float.IsFinite(q.Z) || !float.IsFinite(q.W))
        {
            return Quaternion.Identity;
        }

        float lenSq = q.LengthSquared();
        if (!float.IsFinite(lenSq) || lenSq < QuaternionEpsilonSq)
        {
            return Quaternion.Identity;
        }

        return Quaternion.Normalize(q);
    }

    private static Quaternion EnsurePositiveW(Quaternion q)
    {
        return q.W < 0f ? new Quaternion(-q.X, -q.Y, -q.Z, -q.W) : q;
    }

    private sealed class PresenceChannel
    {
        private float _weight;
        private float _missingSeconds;

        public float Step(bool visible, float dt, bool isTrackingLost)
        {
            if (visible && !isTrackingLost)
            {
                _missingSeconds = 0f;
                _weight = Math.Clamp(_weight + (dt / RampUpSeconds), 0f, 1f);
            }
            else if (isTrackingLost)
            {
                _missingSeconds = GraceHoldSeconds;
            }
            else
            {
                _missingSeconds += dt;
                if (_missingSeconds > GraceHoldSeconds)
                {
                    _weight = Math.Clamp(_weight - (dt / RampDownSeconds), 0f, 1f);
                }
            }

            return _weight;
        }

        public void Reset()
        {
            _weight = 0f;
            _missingSeconds = 0f;
        }
    }

    private sealed class Vec3Filter
    {
        private readonly OneEuroFilter _x = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
        private readonly OneEuroFilter _y = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
        private readonly OneEuroFilter _z = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);

        public Vector3 Last { get; private set; } = Vector3.Zero;

        public Vector3 Bypass(Vector3 v)
        {
            Vector3 safe = IsFinite(v) ? v : Vector3.Zero;
            _x.Seed(safe.X);
            _y.Seed(safe.Y);
            _z.Seed(safe.Z);
            Last = safe;
            return safe;
        }

        public Vector3 Filter(
            Vector3 v,
            float minCutoff,
            float beta,
            float depthMinCutoff,
            float depthBeta,
            float dCutoff,
            float dt)
        {
            Vector3 safe = IsFinite(v) ? v : Last;
            SetParams(_x, minCutoff, beta, dCutoff);
            SetParams(_y, minCutoff, beta, dCutoff);
            SetParams(_z, depthMinCutoff, depthBeta, dCutoff);

            var filtered = new Vector3(
                _x.Filter(safe.X, dt),
                _y.Filter(safe.Y, dt),
                _z.Filter(safe.Z, dt));
            Last = IsFinite(filtered) ? filtered : safe;
            return Last;
        }

        public void Reset()
        {
            _x.Reset();
            _y.Reset();
            _z.Reset();
            Last = Vector3.Zero;
        }
    }

    private sealed class QuatFilter
    {
        private readonly OneEuroFilter _x = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
        private readonly OneEuroFilter _y = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
        private readonly OneEuroFilter _z = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
        private readonly OneEuroFilter _w = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
        private bool _hasPrev;
        private Quaternion _prev = Quaternion.Identity;

        public Quaternion LastOrIdentity => _prev;

        public Quaternion Bypass(Quaternion value)
        {
            Quaternion q = EnsurePositiveW(SanitizeQuaternion(value));
            _x.Seed(q.X);
            _y.Seed(q.Y);
            _z.Seed(q.Z);
            _w.Seed(q.W);
            _prev = q;
            _hasPrev = true;
            return q;
        }

        public Quaternion Filter(Quaternion value, float minCutoff, float beta, float dCutoff, float dt)
        {
            Quaternion q = SanitizeQuaternion(value);
            if (_hasPrev && Quaternion.Dot(q, _prev) < 0f)
            {
                q = new Quaternion(-q.X, -q.Y, -q.Z, -q.W);
            }

            SetParams(_x, minCutoff, beta, dCutoff);
            SetParams(_y, minCutoff, beta, dCutoff);
            SetParams(_z, minCutoff, beta, dCutoff);
            SetParams(_w, minCutoff, beta, dCutoff);

            var filtered = new Quaternion(
                _x.Filter(q.X, dt),
                _y.Filter(q.Y, dt),
                _z.Filter(q.Z, dt),
                _w.Filter(q.W, dt));
            filtered = EnsurePositiveW(SanitizeQuaternion(filtered));
            _prev = filtered;
            _hasPrev = true;
            return filtered;
        }

        public void Reset()
        {
            _x.Reset();
            _y.Reset();
            _z.Reset();
            _w.Reset();
            _prev = Quaternion.Identity;
            _hasPrev = false;
        }
    }

    private sealed class ArmFilter
    {
        public Vec3Filter Offset { get; } = new();

        public QuatFilter Clav { get; } = new();

        public QuatFilter Upper { get; } = new();

        public QuatFilter Forearm { get; } = new();

        public QuatFilter Wrist { get; } = new();

        public bool LastUseDirect { get; set; }

        public void Reset()
        {
            Offset.Reset();
            Clav.Reset();
            Upper.Reset();
            Forearm.Reset();
            Wrist.Reset();
            LastUseDirect = false;
        }
    }

    private sealed class FingerFilter
    {
        private readonly OneEuroFilter _mcpCurl = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
        private readonly OneEuroFilter _mcpSplay = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
        private readonly OneEuroFilter _pipCurl = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
        private readonly OneEuroFilter _dipCurl = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);

        public FingerCurlTarget Bypass(FingerCurlTarget t)
        {
            _mcpCurl.Seed(t.McpCurlRad);
            _mcpSplay.Seed(t.McpSplayRad);
            _pipCurl.Seed(t.PipCurlRad);
            _dipCurl.Seed(t.DipCurlRad);
            return t;
        }

        public FingerCurlTarget Filter(FingerCurlTarget t, float minCutoff, float beta, float dCutoff, float dt)
        {
            SetParams(_mcpCurl, minCutoff, beta, dCutoff);
            SetParams(_mcpSplay, minCutoff, beta, dCutoff);
            SetParams(_pipCurl, minCutoff, beta, dCutoff);
            SetParams(_dipCurl, minCutoff, beta, dCutoff);
            return new FingerCurlTarget(
                _mcpCurl.Filter(t.McpCurlRad, dt),
                _mcpSplay.Filter(t.McpSplayRad, dt),
                _pipCurl.Filter(t.PipCurlRad, dt),
                _dipCurl.Filter(t.DipCurlRad, dt));
        }

        public void Reset()
        {
            _mcpCurl.Reset();
            _mcpSplay.Reset();
            _pipCurl.Reset();
            _dipCurl.Reset();
        }
    }

    private sealed class HandFilter
    {
        private readonly OneEuroFilter _thumbX = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
        private readonly OneEuroFilter _thumbY = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
        private readonly OneEuroFilter _thumbZ = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
        private readonly OneEuroFilter _thumbDistal = new(MaxMinCutoff, MaxBeta, DefaultDCutoff);
        private readonly FingerFilter _index = new();
        private readonly FingerFilter _middle = new();
        private readonly FingerFilter _ring = new();
        private readonly FingerFilter _pinky = new();

        public HandPoseTarget Last { get; private set; } = HandPoseTarget.Empty;

        public HandPoseTarget Bypass(HandPoseTarget t)
        {
            _thumbX.Seed(t.ThumbDirInPalm.X);
            _thumbY.Seed(t.ThumbDirInPalm.Y);
            _thumbZ.Seed(t.ThumbDirInPalm.Z);
            _thumbDistal.Seed(t.ThumbDistalCurlRad);
            var outTarget = new HandPoseTarget(
                t.Weight,
                t.ThumbDirInPalm,
                t.ThumbDistalCurlRad,
                _index.Bypass(t.Index),
                _middle.Bypass(t.Middle),
                _ring.Bypass(t.Ring),
                _pinky.Bypass(t.Pinky));
            Last = outTarget;
            return outTarget;
        }

        public HandPoseTarget Filter(HandPoseTarget t, float minCutoff, float beta, float dCutoff, float dt)
        {
            SetParams(_thumbX, minCutoff, beta, dCutoff);
            SetParams(_thumbY, minCutoff, beta, dCutoff);
            SetParams(_thumbZ, minCutoff, beta, dCutoff);
            SetParams(_thumbDistal, minCutoff, beta, dCutoff);

            var dir = new Vector3(
                _thumbX.Filter(t.ThumbDirInPalm.X, dt),
                _thumbY.Filter(t.ThumbDirInPalm.Y, dt),
                _thumbZ.Filter(t.ThumbDirInPalm.Z, dt));
            if (!TryNormalize(dir, out dir))
            {
                dir = RestThumbDirInPalm;
            }

            var outTarget = new HandPoseTarget(
                t.Weight,
                dir,
                _thumbDistal.Filter(t.ThumbDistalCurlRad, dt),
                _index.Filter(t.Index, minCutoff, beta, dCutoff, dt),
                _middle.Filter(t.Middle, minCutoff, beta, dCutoff, dt),
                _ring.Filter(t.Ring, minCutoff, beta, dCutoff, dt),
                _pinky.Filter(t.Pinky, minCutoff, beta, dCutoff, dt));
            Last = outTarget;
            return outTarget;
        }

        public void Reset()
        {
            _thumbX.Reset();
            _thumbY.Reset();
            _thumbZ.Reset();
            _thumbDistal.Reset();
            _index.Reset();
            _middle.Reset();
            _ring.Reset();
            _pinky.Reset();
            Last = HandPoseTarget.Empty;
        }
    }

    private static void SetParams(OneEuroFilter filter, float minCutoff, float beta, float dCutoff)
    {
        filter.MinCutoff = minCutoff;
        filter.Beta = beta;
        filter.DCutoff = dCutoff;
    }
}
