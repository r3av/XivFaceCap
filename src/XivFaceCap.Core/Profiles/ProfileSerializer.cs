using System.Text;
using System.Text.Json;
using XivFaceCap.Core.Model;

namespace XivFaceCap.Core.Profiles;

/// <summary>
/// Result of validating a <see cref="RigPoseProfile"/> against schema version 1 rules.
/// </summary>
public sealed record ProfileValidationResult(bool IsValid, IReadOnlyList<string> Errors);

/// <summary>
/// Validates, normalizes, serializes, and deserializes <see cref="RigPoseProfile"/> JSON documents.
/// </summary>
public static class ProfileSerializer
{
    private const float MinQuaternionLengthSquared = 1e-12f;

    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        NewLine = "\n",
    };

    public static ProfileValidationResult Validate(RigPoseProfile? profile)
    {
        List<string> errors = [];

        if (profile is null)
        {
            errors.Add("Profile cannot be null.");
            return new ProfileValidationResult(false, errors);
        }

        if (profile.SchemaVersion != RigPoseProfile.CurrentSchemaVersion)
        {
            errors.Add($"Unsupported schemaVersion '{profile.SchemaVersion}'. Expected {RigPoseProfile.CurrentSchemaVersion}.");
        }

        if (string.IsNullOrWhiteSpace(profile.Id))
        {
            errors.Add("Profile id must be a non-empty string.");
        }

        if (!float.IsFinite(profile.ReferenceHeadScale) || profile.ReferenceHeadScale <= 0f)
        {
            errors.Add($"referenceHeadScale must be finite and greater than 0, got {profile.ReferenceHeadScale}.");
        }

        if (profile.Entries is null)
        {
            errors.Add("entries dictionary cannot be null.");
            return new ProfileValidationResult(false, errors);
        }

        foreach (KeyValuePair<string, List<BoneDeltaEntry>> pair in profile.Entries)
        {
            string key = pair.Key;
            if (!BlendShapeNames.TryParse(key, out _))
            {
                errors.Add($"Unknown or non-canonical blendshape key '{key}'.");
            }

            List<BoneDeltaEntry>? entryList = pair.Value;
            if (entryList is null)
            {
                errors.Add($"Entry list for blendshape '{key}' cannot be null.");
                continue;
            }

            for (int i = 0; i < entryList.Count; i++)
            {
                BoneDeltaEntry? entry = entryList[i];
                if (entry is null)
                {
                    errors.Add($"Entry {i} for blendshape '{key}' cannot be null.");
                    continue;
                }

                if (string.IsNullOrWhiteSpace(entry.BoneName))
                {
                    errors.Add($"Entry {i} for blendshape '{key}' has an empty boneName.");
                }

                if (entry.Translation is null || entry.Translation.Length != 3)
                {
                    errors.Add($"Entry {i} for blendshape '{key}' must have a translation array of length 3.");
                }
                else if (!AreAllFinite(entry.Translation))
                {
                    errors.Add($"Entry {i} for blendshape '{key}' has non-finite translation values.");
                }

                if (entry.Rotation is null || entry.Rotation.Length != 4)
                {
                    errors.Add($"Entry {i} for blendshape '{key}' must have a rotation array of length 4.");
                }
                else if (!AreAllFinite(entry.Rotation))
                {
                    errors.Add($"Entry {i} for blendshape '{key}' has non-finite rotation values.");
                }
                else
                {
                    float lengthSquared = ComputeLengthSquared(entry.Rotation);
                    if (!float.IsFinite(lengthSquared) || lengthSquared < MinQuaternionLengthSquared)
                    {
                        errors.Add($"Entry {i} for blendshape '{key}' has a zero-length rotation quaternion.");
                    }
                }
            }
        }

        if (profile.FaceRig is not null)
        {
            ValidateFaceRig(profile.FaceRig, errors);
        }

        return new ProfileValidationResult(errors.Count == 0, errors);
    }

    public static RigPoseProfile Deserialize(string json)
    {
        if (string.IsNullOrWhiteSpace(json))
        {
            throw new InvalidDataException("Profile JSON cannot be null or empty.");
        }

        RigPoseProfile? parsed;
        try
        {
            parsed = JsonSerializer.Deserialize<RigPoseProfile>(json, JsonOptions);
        }
        catch (JsonException ex)
        {
            throw new InvalidDataException($"Failed to parse rig pose profile JSON: {ex.Message}", ex);
        }

        if (parsed is null)
        {
            throw new InvalidDataException("Profile JSON deserialized to null.");
        }

        ProfileValidationResult validation = Validate(parsed);
        if (!validation.IsValid)
        {
            throw new InvalidDataException("Invalid rig pose profile: " + string.Join(" ", validation.Errors));
        }

        return NormalizeCopy(parsed);
    }

    public static string Serialize(RigPoseProfile profile)
    {
        ProfileValidationResult validation = Validate(profile);
        if (!validation.IsValid)
        {
            throw new InvalidDataException("Invalid rig pose profile: " + string.Join(" ", validation.Errors));
        }

        RigPoseProfile normalized = NormalizeCopy(profile);
        return JsonSerializer.Serialize(normalized, JsonOptions) + "\n";
    }

    public static RigPoseProfile LoadFromFile(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        string json = File.ReadAllText(path, Encoding.UTF8);
        return Deserialize(json);
    }

    public static void SaveToFile(string path, RigPoseProfile profile)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        string json = Serialize(profile);

        string? directory = Path.GetDirectoryName(Path.GetFullPath(path));
        if (!string.IsNullOrEmpty(directory))
        {
            Directory.CreateDirectory(directory);
        }

        File.WriteAllText(path, json, Utf8NoBom);
    }

    private static void ValidateFaceRig(FaceRigData faceRig, List<string> errors)
    {
        if (faceRig.Bones is null)
        {
            errors.Add("faceRig.bones cannot be null.");
            return;
        }

        int boneCount = faceRig.Bones.Count;
        for (int i = 0; i < boneCount; i++)
        {
            FaceRigBone? bone = faceRig.Bones[i];
            if (bone is null)
            {
                errors.Add($"faceRig.bones[{i}] cannot be null.");
                continue;
            }

            if (string.IsNullOrWhiteSpace(bone.Name))
            {
                errors.Add($"faceRig.bones[{i}] has an empty name.");
            }

            if (bone.ParentIndex < -1 || bone.ParentIndex >= boneCount)
            {
                errors.Add($"faceRig.bones[{i}] has invalid parentIndex '{bone.ParentIndex}' for {boneCount} bones.");
            }

            ValidateFloatArray(bone.RefTranslation, 3, $"faceRig.bones[{i}].refTranslation", errors);
            ValidateQuaternionArray(bone.RefRotation, $"faceRig.bones[{i}].refRotation", errors);
            ValidateFloatArray(bone.RotMin, 3, $"faceRig.bones[{i}].rotMin", errors);
            ValidateFloatArray(bone.RotMax, 3, $"faceRig.bones[{i}].rotMax", errors);
            ValidateFloatArray(bone.TransMin, 3, $"faceRig.bones[{i}].transMin", errors);
            ValidateFloatArray(bone.TransMax, 3, $"faceRig.bones[{i}].transMax", errors);
            ValidateFloatArray(bone.TransToRot, 9, $"faceRig.bones[{i}].transToRot", errors);
        }

        if (faceRig.Extremes is null)
        {
            errors.Add("faceRig.extremes cannot be null.");
            return;
        }

        foreach (KeyValuePair<string, List<BoneDeltaEntry>> pair in faceRig.Extremes)
        {
            if (string.IsNullOrWhiteSpace(pair.Key))
            {
                errors.Add("faceRig.extremes contains an empty key.");
                continue;
            }

            List<BoneDeltaEntry>? entryList = pair.Value;
            if (entryList is null)
            {
                errors.Add($"faceRig.extremes['{pair.Key}'] cannot be null.");
                continue;
            }

            for (int i = 0; i < entryList.Count; i++)
            {
                BoneDeltaEntry? entry = entryList[i];
                if (entry is null)
                {
                    errors.Add($"faceRig.extremes['{pair.Key}'][{i}] cannot be null.");
                    continue;
                }

                if (string.IsNullOrWhiteSpace(entry.BoneName))
                {
                    errors.Add($"faceRig.extremes['{pair.Key}'][{i}] has an empty boneName.");
                }

                ValidateFloatArray(entry.Translation, 3, $"faceRig.extremes['{pair.Key}'][{i}].translation", errors);
                ValidateQuaternionArray(entry.Rotation, $"faceRig.extremes['{pair.Key}'][{i}].rotation", errors);
            }
        }
    }

    private static void ValidateFloatArray(float[]? values, int expectedLength, string label, List<string> errors)
    {
        if (values is null || values.Length != expectedLength)
        {
            errors.Add($"{label} must have length {expectedLength}.");
        }
        else if (!AreAllFinite(values))
        {
            errors.Add($"{label} has non-finite values.");
        }
    }

    private static void ValidateQuaternionArray(float[]? values, string label, List<string> errors)
    {
        if (values is null || values.Length != 4)
        {
            errors.Add($"{label} must have length 4.");
        }
        else if (!AreAllFinite(values))
        {
            errors.Add($"{label} has non-finite values.");
        }
        else
        {
            float lengthSquared = ComputeLengthSquared(values);
            if (!float.IsFinite(lengthSquared) || lengthSquared < MinQuaternionLengthSquared)
            {
                errors.Add($"{label} has a zero-length quaternion.");
            }
        }
    }

    private static RigPoseProfile NormalizeCopy(RigPoseProfile profile)
    {
        Dictionary<string, List<BoneDeltaEntry>> entries = new(profile.Entries.Count, StringComparer.Ordinal);

        foreach (KeyValuePair<string, List<BoneDeltaEntry>> pair in profile.Entries.OrderBy(static kv => kv.Key, StringComparer.Ordinal))
        {
            entries[pair.Key] = NormalizeDeltaList(pair.Value);
        }

        FaceRigData? normalizedRig = profile.FaceRig is null ? null : NormalizeFaceRig(profile.FaceRig);
        return profile with { Entries = entries, FaceRig = normalizedRig };
    }

    private static FaceRigData NormalizeFaceRig(FaceRigData rig)
    {
        var bones = new List<FaceRigBone>(rig.Bones.Count);
        for (int i = 0; i < rig.Bones.Count; i++)
        {
            FaceRigBone bone = rig.Bones[i];
            bones.Add(new FaceRigBone
            {
                Name = bone.Name,
                ParentIndex = bone.ParentIndex,
                RefTranslation = CopyFloatArray(bone.RefTranslation),
                RefRotation = NormalizeQuaternionArray(bone.RefRotation),
                RotMin = CopyFloatArray(bone.RotMin),
                RotMax = CopyFloatArray(bone.RotMax),
                TransMin = CopyFloatArray(bone.TransMin),
                TransMax = CopyFloatArray(bone.TransMax),
                TransToRot = CopyFloatArray(bone.TransToRot),
            });
        }

        var extremes = new Dictionary<string, List<BoneDeltaEntry>>(rig.Extremes.Count, StringComparer.Ordinal);
        foreach (KeyValuePair<string, List<BoneDeltaEntry>> pair in rig.Extremes.OrderBy(static kv => kv.Key, StringComparer.Ordinal))
        {
            extremes[pair.Key] = NormalizeDeltaList(pair.Value);
        }

        return rig with
        {
            Bones = bones,
            Extremes = extremes,
        };
    }

    private static List<BoneDeltaEntry> NormalizeDeltaList(List<BoneDeltaEntry> source)
    {
        var normalizedList = new List<BoneDeltaEntry>(source.Count);
        foreach (BoneDeltaEntry entry in source)
        {
            normalizedList.Add(new BoneDeltaEntry
            {
                BoneName = entry.BoneName,
                Translation = CopyFloatArray(entry.Translation),
                Rotation = NormalizeQuaternionArray(entry.Rotation),
            });
        }

        return normalizedList;
    }

    private static float[] CopyFloatArray(float[] source)
    {
        var copy = new float[source.Length];
        for (int i = 0; i < source.Length; i++)
        {
            copy[i] = NormalizeZero(source[i]);
        }

        return copy;
    }

    private static float[] NormalizeQuaternionArray(float[] source)
    {
        float length = MathF.Sqrt(ComputeLengthSquared(source));
        float invLength = 1f / length;
        float x = source[0] * invLength;
        float y = source[1] * invLength;
        float z = source[2] * invLength;
        float w = source[3] * invLength;

        if (w < 0f)
        {
            x = -x;
            y = -y;
            z = -z;
            w = -w;
        }

        return [NormalizeZero(x), NormalizeZero(y), NormalizeZero(z), NormalizeZero(w)];
    }

    private static bool AreAllFinite(float[] values)
    {
        for (int i = 0; i < values.Length; i++)
        {
            if (!float.IsFinite(values[i]))
            {
                return false;
            }
        }

        return true;
    }

    private static float ComputeLengthSquared(float[] q)
    {
        return (q[0] * q[0]) + (q[1] * q[1]) + (q[2] * q[2]) + (q[3] * q[3]);
    }

    private static float NormalizeZero(float value)
    {
        return value == 0f ? 0f : value;
    }
}
