using System.Numerics;

namespace XivFaceCap.Core.Model;

/// <summary>
/// Solved curl and splay angles (radians) for a single three-segment finger (index/middle/ring/pinky).
/// </summary>
public readonly record struct FingerCurlTarget(
    float McpCurlRad,
    float McpSplayRad,
    float PipCurlRad,
    float DipCurlRad)
{
    public static FingerCurlTarget Zero { get; } = new(0f, 0f, 0f, 0f);
}

/// <summary>
/// Solved finger pose targets for one hand, expressed in the hand's local palm frame.
/// </summary>
public readonly record struct HandPoseTarget(
    float Weight,
    Vector3 ThumbDirInPalm,
    float ThumbDistalCurlRad,
    FingerCurlTarget Index,
    FingerCurlTarget Middle,
    FingerCurlTarget Ring,
    FingerCurlTarget Pinky)
{
    public static HandPoseTarget Empty { get; } = new(
        0f,
        new Vector3(0.72f, -0.48f, 0.50f),
        0f,
        FingerCurlTarget.Zero,
        FingerCurlTarget.Zero,
        FingerCurlTarget.Zero,
        FingerCurlTarget.Zero);
}

/// <summary>
/// Solved upper-arm, forearm, wrist, and clavicle rotation targets for one arm in canonical FFXIV model space.
/// </summary>
public readonly record struct ArmPoseTarget(
    float UpperArmWeight,
    Quaternion ClavicleDelta,
    Quaternion UpperArmModelRotation,
    float ForearmWeight,
    Quaternion ForearmModelRotation,
    float WristWeight,
    Quaternion WristModelRotation)
{
    public static ArmPoseTarget Empty { get; } = new(
        0f,
        Quaternion.Identity,
        Quaternion.Identity,
        0f,
        Quaternion.Identity,
        0f,
        Quaternion.Identity);
}

/// <summary>
/// Immutable per-tick solved body, arm, wrist, and hand pose targets consumed by PoseHookService.
/// </summary>
public sealed record BodyPoseOutput(
    bool HasAnyActive,
    float SpineWeight,
    Quaternion SpineRotationDelta,
    ArmPoseTarget LeftArm,
    ArmPoseTarget RightArm,
    HandPoseTarget LeftHand,
    HandPoseTarget RightHand)
{
    public static BodyPoseOutput Empty { get; } = new(
        false,
        0f,
        Quaternion.Identity,
        ArmPoseTarget.Empty,
        ArmPoseTarget.Empty,
        HandPoseTarget.Empty,
        HandPoseTarget.Empty);
}

/// <summary>
/// Verified Dawntrail body, arm, hand, and finger bone names and strict allowlist.
/// </summary>
public static class DawntrailBodyBones
{
    public const string RootWaist = "n_hara";
    public const string SpineA = "j_sebo_a";
    public const string SpineB = "j_sebo_b";
    public const string SpineC = "j_sebo_c";

    public const string LeftClavicle = "j_sako_l";
    public const string RightClavicle = "j_sako_r";
    public const string LeftUpperArm = "j_ude_a_l";
    public const string RightUpperArm = "j_ude_a_r";
    public const string LeftForearm = "j_ude_b_l";
    public const string RightForearm = "j_ude_b_r";
    public const string LeftHand = "j_te_l";
    public const string RightHand = "j_te_r";

    public const string LeftThumbA = "j_oya_a_l";
    public const string LeftThumbB = "j_oya_b_l";
    public const string LeftIndexA = "j_hito_a_l";
    public const string LeftIndexB = "j_hito_b_l";
    public const string LeftMiddleA = "j_naka_a_l";
    public const string LeftMiddleB = "j_naka_b_l";
    public const string LeftRingA = "j_kusu_a_l";
    public const string LeftRingB = "j_kusu_b_l";
    public const string LeftPinkyA = "j_ko_a_l";
    public const string LeftPinkyB = "j_ko_b_l";

    public const string RightThumbA = "j_oya_a_r";
    public const string RightThumbB = "j_oya_b_r";
    public const string RightIndexA = "j_hito_a_r";
    public const string RightIndexB = "j_hito_b_r";
    public const string RightMiddleA = "j_naka_a_r";
    public const string RightMiddleB = "j_naka_b_r";
    public const string RightRingA = "j_kusu_a_r";
    public const string RightRingB = "j_kusu_b_r";
    public const string RightPinkyA = "j_ko_a_r";
    public const string RightPinkyB = "j_ko_b_r";

    public const string LeftIndexC = "iv_hito_c_l";
    public const string LeftMiddleC = "iv_naka_c_l";
    public const string LeftRingC = "iv_kusu_c_l";
    public const string LeftPinkyC = "iv_ko_c_l";

    public const string RightIndexC = "iv_hito_c_r";
    public const string RightMiddleC = "iv_naka_c_r";
    public const string RightRingC = "iv_kusu_c_r";
    public const string RightPinkyC = "iv_ko_c_r";

    private static readonly HashSet<string> AllowedBones = new(StringComparer.OrdinalIgnoreCase)
    {
        RootWaist,
        SpineA,
        SpineB,
        SpineC,
        LeftClavicle,
        RightClavicle,
        LeftUpperArm,
        RightUpperArm,
        LeftForearm,
        RightForearm,
        LeftHand,
        RightHand,
        LeftThumbA,
        LeftThumbB,
        LeftIndexA,
        LeftIndexB,
        LeftMiddleA,
        LeftMiddleB,
        LeftRingA,
        LeftRingB,
        LeftPinkyA,
        LeftPinkyB,
        RightThumbA,
        RightThumbB,
        RightIndexA,
        RightIndexB,
        RightMiddleA,
        RightMiddleB,
        RightRingA,
        RightRingB,
        RightPinkyA,
        RightPinkyB,
        LeftIndexC,
        LeftMiddleC,
        LeftRingC,
        LeftPinkyC,
        RightIndexC,
        RightMiddleC,
        RightRingC,
        RightPinkyC,
    };

    public static bool IsAllowedBodyOrHandBone(string? boneName)
    {
        return !string.IsNullOrWhiteSpace(boneName) && AllowedBones.Contains(boneName);
    }
}
