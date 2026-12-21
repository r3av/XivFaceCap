using XivFaceCap.Core.Profiles;

namespace XivFaceCap.Core.Model;

/// <summary>
/// Allowlist helpers for genuine Dawntrail facial expression bones (<c>j_f_*</c>),
/// excluding head/eye gaze roots and non-animated parameter bones so profiles never drive head or neck movement.
/// </summary>
public static class DawntrailFacialBones
{
    public static bool IsGenuineExpressionBone(string? boneName)
    {
        if (string.IsNullOrWhiteSpace(boneName))
        {
            return false;
        }

        return boneName.StartsWith("j_f_", StringComparison.OrdinalIgnoreCase)
            && !string.Equals(boneName, "j_f_face", StringComparison.OrdinalIgnoreCase)
            && !string.Equals(boneName, "j_f_eye_l", StringComparison.OrdinalIgnoreCase)
            && !string.Equals(boneName, "j_f_eye_r", StringComparison.OrdinalIgnoreCase)
            && !boneName.StartsWith("j_f_noanim_", StringComparison.OrdinalIgnoreCase)
            && !boneName.StartsWith("j_f_eyeprm", StringComparison.OrdinalIgnoreCase)
            && !boneName.StartsWith("j_f_irisprm", StringComparison.OrdinalIgnoreCase)
            && !boneName.StartsWith("j_f_eyepuru", StringComparison.OrdinalIgnoreCase);
    }

    public static bool ProfileContainsNonFacialBones(RigPoseProfile? profile)
    {
        if (profile?.Entries is null || profile.Entries.Count == 0)
        {
            return false;
        }

        foreach (List<BoneDeltaEntry>? list in profile.Entries.Values)
        {
            if (list is null)
            {
                continue;
            }

            for (int i = 0; i < list.Count; i++)
            {
                BoneDeltaEntry? entry = list[i];
                if (entry is not null && !IsGenuineExpressionBone(entry.BoneName))
                {
                    return true;
                }
            }
        }

        return false;
    }

    public static int CountGenuineExpressionEntries(RigPoseProfile? profile)
    {
        if (profile?.Entries is null || profile.Entries.Count == 0)
        {
            return 0;
        }

        int count = 0;
        foreach (List<BoneDeltaEntry>? list in profile.Entries.Values)
        {
            if (list is null)
            {
                continue;
            }

            for (int i = 0; i < list.Count; i++)
            {
                BoneDeltaEntry? entry = list[i];
                if (entry is not null && IsGenuineExpressionBone(entry.BoneName))
                {
                    count++;
                }
            }
        }

        return count;
    }
}
