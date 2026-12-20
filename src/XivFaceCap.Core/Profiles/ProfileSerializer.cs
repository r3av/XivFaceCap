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

    private static RigPoseProfile NormalizeCopy(RigPoseProfile profile)
    {
        Dictionary<string, List<BoneDeltaEntry>> entries = new(profile.Entries.Count, StringComparer.Ordinal);

        foreach (KeyValuePair<string, List<BoneDeltaEntry>> pair in profile.Entries.OrderBy(static kv => kv.Key, StringComparer.Ordinal))
        {
            List<BoneDeltaEntry> normalizedList = new(pair.Value.Count);
            foreach (BoneDeltaEntry entry in pair.Value)
            {
                float length = MathF.Sqrt(ComputeLengthSquared(entry.Rotation));
                float invLength = 1f / length;
                float x = entry.Rotation[0] * invLength;
                float y = entry.Rotation[1] * invLength;
                float z = entry.Rotation[2] * invLength;
                float w = entry.Rotation[3] * invLength;

                if (w < 0f)
                {
                    x = -x;
                    y = -y;
                    z = -z;
                    w = -w;
                }

                normalizedList.Add(new BoneDeltaEntry
                {
                    BoneName = entry.BoneName,
                    Translation = [entry.Translation[0], entry.Translation[1], entry.Translation[2]],
                    Rotation = [NormalizeZero(x), NormalizeZero(y), NormalizeZero(z), NormalizeZero(w)],
                });
            }

            entries[pair.Key] = normalizedList;
        }

        return profile with { Entries = entries };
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
