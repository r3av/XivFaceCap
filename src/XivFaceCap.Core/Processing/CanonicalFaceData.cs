using System.Buffers.Binary;
using System.Numerics;

namespace XivFaceCap.Core.Processing;

/// <summary>
/// Canonical 729-vertex neutral face geometry, rigid frontal Procrustes/PnP weights, symmetric vertex
/// mirroring table, iris rings, and anatomical landmark subsets for Google GNM Head v4.0 / GLR-Small.
/// </summary>
/// <remarks>
/// Attributions:
/// <list type="bullet">
/// <item><description>
/// <c>NeutralVerticesBase64</c>, <c>MirrorIndexBase64</c>, iris indices, and anatomical subsets:
/// derived from <c>gnm_head.npz</c> and <c>glr_head_small/metadata.json</c> in
/// <c>google/GNM</c> v4.0 (Apache-2.0 License), origin shifted by <c>(0, 26.5, 11.0)</c> cm.
/// </description></item>
/// <item><description>
/// Geometric face-rig methodology (2D alignment, extreme interpolation, follow-bone binding, and
/// game-legal bounds): adapted from <c>extrant/Posegraph</c> (MIT License).
/// </description></item>
/// </list>
/// Coordinate convention: +X = subject's left, +Y = up, +Z = forward toward camera (centimeters).
/// </remarks>
public static class CanonicalFaceData
{
    public const int VertexCount = 729;
    public const float EyeballRadiusCm = 1.33f;

    public const int EyeRightUpper = 541;
    public const int EyeRightLower = 550;
    public const int EyeRightOuter = 546;
    public const int EyeRightInner = 557;

    public const int EyeLeftUpper = 170;
    public const int EyeLeftLower = 179;
    public const int EyeLeftOuter = 175;
    public const int EyeLeftInner = 186;

    public const int BrowRightOuter = 398;
    public const int BrowRightMid = 396;
    public const int BrowRightInner = 395;

    public const int BrowLeftOuter = 12;
    public const int BrowLeftMid = 10;
    public const int BrowLeftInner = 9;

    public const int CornerRight = 510;
    public const int CornerLeft = 135;

    public const int UpperLipIn = 226;
    public const int UpperLipInLeft = 227;
    public const int UpperLipInRight = 597;
    public const int UpperLipOut = 128;
    public const int LowerLipIn = 233;
    public const int LowerLipInLeft = 234;
    public const int LowerLipInRight = 603;
    public const int LowerLipOut = 137;
    public const int FrontChin = 92;
    public const int Chin = 96;
    public const int NoseBase = 148;

    private const string NeutralVerticesBase64 =
        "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";

    private const string MirrorIndexBase64 =
        "AAABAAIAAwAEAAUABgAHAAgAiwGMAY0BjgGPAZABkQGSAZMBlAGVAZYBlwGYAZkBmgGbAZwBnQGeAZ8BoAGhAaIBIQCjAaQBpQGm" +
        "AacBqAGpAaoBqwGsAa0BrgGvAbABsQGyAbMBtAG1AbYBtwG4AbkBugG7AbwBvQG+Ab8BwAHBAcIBwwFDAMQBxQHGAccByAHJAcoB" +
        "ywHMAc0BTgDOAc8B0AHRAdIB0wHUAdUB1gHXAdgB2QHaAVwA2wHcAd0BYADeAd8B4AHhAeIBZgDjAeQB5QHmAWsAbADnAegB6QHq" +
        "AesB7AHtAe4B7wF2APAB8QHyAfMB9AH1AfYB9wF/AIAA+AH5AfoB+wH8Af0B/gH/AYkAAAIBAgICAwIEAgUCBgIHApIAkwCUAAgC" +
        "CQIKAgsCDAINAg4CDwIQAhECEgITAhQCFQIWAhcCGAIZAhoCGwIcAh0CHgIfAiACIQIiAiMCJAIlAiYCJwIoAikCKgIrAiwCLQIu" +
        "Ai8CMAIxAjICMwI0AjUCNgI3AjgCOQI6AjsCPAI9Aj4CPwJAAkECQgJDAkQCRQJGAkcCSAJJAkoCSwJMAk0CTgJPAlACUQJSAlMC" +
        "VALiAFUCVgJXAlgCWQJaAukAWwJcAl0CXgJfAmAC8ABhAmICYwJkAvUAZQJmAmcC+QBoAmkCagJrAv4AbAJtAm4CbwIDAQQBcAJx" +
        "AnICCAFzAnQCdQJ2AncCDgF4AnkCegJ7AhMBFAF8An0CfgJ/AoACGgGBAoICgwKEAoUChgIhASIBhwKIAokCigKLAowCjQKOAisB" +
        "jwKQApECkgIwAZMClAKVApYClwKYAjcBmQKaApsCnAKdAp4CnwKgAkABoQKiAqMCRAGkAqUCpgKnAqgCSgGpAqoCTQGrAqwCUAGt" +
        "Aq4CrwKwAlUBVgGxArICWQGzArQCtQK2ArcCXwG4ArkCugK7ArwCvQK+Ar8CwALBAsICwwLEAsUCxgLHAsgCyQLKAssCdAF1AcwC" +
        "zQJ4AXkBzgLPAtAC0QLSAtMC1ALVAoIBgwHWAtcC2AKHAYgBiQGKAQkACgALAAwADQAOAA8AEAARABIAEwAUABUAFgAXABgAGQAa" +
        "ABsAHAAdAB4AHwAgACIAIwAkACUAJgAnACgAKQAqACsALAAtAC4ALwAwADEAMgAzADQANQA2ADcAOAA5ADoAOwA8AD0APgA/AEAA" +
        "QQBCAEQARQBGAEcASABJAEoASwBMAE0ATwBQAFEAUgBTAFQAVQBWAFcAWABZAFoAWwBdAF4AXwBhAGIAYwBkAGUAZwBoAGkAagBt" +
        "AG4AbwBwAHEAcgBzAHQAdQB3AHgAeQB6AHsAfAB9AH4AgQCCAIMAhACFAIYAhwCIAIoAiwCMAI0AjgCPAJAAkQCVAJYAlwCYAJkA" +
        "mgCbAJwAnQCeAJ8AoAChAKIAowCkAKUApgCnAKgAqQCqAKsArACtAK4ArwCwALEAsgCzALQAtQC2ALcAuAC5ALoAuwC8AL0AvgC/" +
        "AMAAwQDCAMMAxADFAMYAxwDIAMkAygDLAMwAzQDOAM8A0ADRANIA0wDUANUA1gDXANgA2QDaANsA3ADdAN4A3wDgAOEA4wDkAOUA" +
        "5gDnAOgA6gDrAOwA7QDuAO8A8QDyAPMA9AD2APcA+AD6APsA/AD9AP8AAAEBAQIBBQEGAQcBCQEKAQsBDAENAQ8BEAERARIBFQEW" +
        "ARcBGAEZARsBHAEdAR4BHwEgASMBJAElASYBJwEoASkBKgEsAS0BLgEvATEBMgEzATQBNQE2ATgBOQE6ATsBPAE9AT4BPwFBAUIB" +
        "QwFFAUYBRwFIAUkBSwFMAU4BTwFRAVIBUwFUAVcBWAFaAVsBXAFdAV4BYAFhAWIBYwFkAWUBZgFnAWgBaQFqAWsBbAFtAW4BbwFw" +
        "AXEBcgFzAXYBdwF6AXsBfAF9AX4BfwGAAYEBhAGFAYYB";

    private static readonly Vector3[] NeutralVerticesBacking = DecodeNeutralVertices();
    private static readonly ushort[] MirrorIndexBacking = DecodeMirrorIndex();

    private static readonly int[] LeftIrisIndicesBacking =
    [
        291, 292, 293, 294, 295, 296, 297, 298,
    ];

    private static readonly int[] RightIrisIndicesBacking =
    [
        647, 648, 649, 650, 651, 652, 653, 654,
    ];

    private static readonly (int LandmarkId, float Weight)[] ProcrustesBasisBacking =
    [
        (0, 0.041009f),
        (1, 0.037855f),
        (3, 0.044164f),
        (4, 0.047319f),
        (7, 0.047319f),
        (45, 0.041009f),
        (49, 0.041009f),
        (59, 0.025237f),
        (60, 0.025237f),
        (148, 0.028391f),
        (167, 0.044164f),
        (175, 0.031546f),
        (186, 0.041009f),
        (197, 0.041009f),
        (204, 0.018927f),
        (212, 0.015773f),
        (220, 0.018927f),
        (240, 0.022082f),
        (242, 0.022082f),
        (430, 0.041009f),
        (434, 0.041009f),
        (444, 0.025237f),
        (445, 0.025237f),
        (538, 0.044164f),
        (546, 0.031546f),
        (557, 0.041009f),
        (568, 0.041009f),
        (575, 0.018927f),
        (583, 0.015773f),
        (591, 0.018927f),
        (610, 0.022082f),
    ];

    private static readonly int[] LipsCornerSubset =
    [
        134, 135, 136, 232, 239, 509, 510, 511, 602, 608,
    ];

    private static readonly int[] LipsOuterUpperSubset =
    [
        128, 129, 130, 131, 132, 133, 134, 504, 505, 506, 507, 508, 509,
    ];

    private static readonly int[] LipsInnerUpperSubset =
    [
        226, 227, 228, 229, 230, 231, 232, 597, 598, 599, 600, 601, 602,
    ];

    private static readonly int[] LipsOuterLowerSubset =
    [
        136, 137, 138, 139, 140, 141, 142, 511, 512, 513, 514, 515, 516,
    ];

    private static readonly int[] LipsInnerLowerSubset =
    [
        233, 234, 235, 236, 237, 238, 239, 603, 604, 605, 606, 607, 608,
    ];

    private static readonly int[] ChinSubset =
    [
        91, 92, 94, 95, 96, 116, 474, 476, 477, 494,
    ];

    private static readonly int[] BrowsSubset =
    [
        2, 5, 6, 9, 10, 11, 12, 13, 14, 37, 38, 41, 42, 43, 44, 47,
        48, 202, 395, 396, 397, 398, 399, 400, 422, 423, 426, 427, 428, 429, 432, 433,
        573,
    ];

    private static readonly int[] CheeksSubset =
    [
        15, 16, 17, 18, 20, 21, 22, 23, 24, 25, 26, 34, 35, 36, 39, 40,
        50, 53, 54, 55, 56, 73, 74, 75, 76, 77, 88, 89, 90, 93, 94, 144,
        145, 401, 402, 403, 404, 406, 407, 408, 409, 410, 411, 412, 419, 420, 421, 424,
        425, 435, 438, 439, 440, 441, 457, 458, 459, 460, 461, 471, 472, 473, 475, 476,
        518, 519,
    ];

    private static readonly int[] NoseSubset =
    [
        0, 1, 3, 8, 19, 20, 51, 52, 68, 69, 70, 71, 72, 117, 146, 147,
        148, 149, 150, 151, 213, 214, 215, 216, 405, 406, 436, 437, 452, 453, 454, 455,
        456, 495, 520, 521, 522, 584, 585, 586, 587,
    ];

    private static readonly int[] TrackedLandmarkIndicesBacking = BuildTrackedLandmarkIndices();
    private static readonly bool[] LipLandmarkMask = BuildLipLandmarkMask();
    private static readonly bool[] SpeechLandmarkMask = BuildSpeechLandmarkMask();

    public static ReadOnlySpan<Vector3> NeutralVertices => NeutralVerticesBacking;

    public static ReadOnlySpan<ushort> MirrorIndex => MirrorIndexBacking;

    public static ReadOnlySpan<int> LeftIrisIndices => LeftIrisIndicesBacking;

    public static ReadOnlySpan<int> RightIrisIndices => RightIrisIndicesBacking;

    public static ReadOnlySpan<(int LandmarkId, float Weight)> ProcrustesBasis => ProcrustesBasisBacking;

    public static float ProcrustesWeightSum { get; } = ComputeProcrustesWeightSum();

    public static ReadOnlySpan<int> TrackedLandmarkIndices => TrackedLandmarkIndicesBacking;

    public static bool IsLipLandmark(int landmarkIndex) =>
        (uint)landmarkIndex < VertexCount && LipLandmarkMask[landmarkIndex];

    public static bool IsSpeechLandmark(int landmarkIndex) =>
        (uint)landmarkIndex < VertexCount && SpeechLandmarkMask[landmarkIndex];

    public static bool TryGetFollowCandidates(string? boneCoreName, out ReadOnlySpan<int> candidates)
    {
        switch (boneCoreName)
        {
            case "uslip":
            case "dslip":
                candidates = LipsCornerSubset;
                return true;
            case "ulip_01":
            case "umlip_01":
            case "ulip_a":
            case "ulip_b":
            case "uago":
                candidates = LipsOuterUpperSubset;
                return true;
            case "ulip_02":
            case "umlip_02":
                candidates = LipsInnerUpperSubset;
                return true;
            case "dlip_01":
            case "dmlip_01":
            case "dlip_a":
            case "dlip_b":
                candidates = LipsOuterLowerSubset;
                return true;
            case "dlip_02":
            case "dmlip_02":
                candidates = LipsInnerLowerSubset;
                return true;
            case "dago":
                candidates = ChinSubset;
                return true;
            case "dmemoto":
            case "hoho":
            case "shoho":
            case "dhoho":
                candidates = CheeksSubset;
                return true;
            case "mayu":
            case "mmayu":
            case "miken_01":
            case "dmiken":
                candidates = BrowsSubset;
                return true;
            case "hana":
                candidates = NoseSubset;
                return true;
            default:
                candidates = default;
                return false;
        }
    }

    public static bool IsBrowFollowCore(string? boneCoreName)
    {
        return boneCoreName is "mayu" or "mmayu" or "miken_01" or "dmiken";
    }

    public static bool IsFollowCore(string? boneCoreName)
    {
        return TryGetFollowCandidates(boneCoreName, out _);
    }

    public static string ExtractBoneCoreName(string boneName, out int sideSign)
    {
        string lower = boneName.ToLowerInvariant();
        if (lower.StartsWith("j_f_", StringComparison.Ordinal))
        {
            lower = lower[4..];
        }

        if (lower.EndsWith("_l", StringComparison.Ordinal))
        {
            sideSign = 1;
            return lower[..^2];
        }

        if (lower.EndsWith("_r", StringComparison.Ordinal))
        {
            sideSign = -1;
            return lower[..^2];
        }

        sideSign = 0;
        return lower;
    }

    private static Vector3[] DecodeNeutralVertices()
    {
        byte[] bytes = Convert.FromBase64String(NeutralVerticesBase64);
        var vertices = new Vector3[VertexCount];
        ReadOnlySpan<byte> span = bytes;
        for (int i = 0; i < VertexCount; i++)
        {
            int offset = i * 12;
            float x = BinaryPrimitives.ReadSingleLittleEndian(span.Slice(offset, 4));
            float y = BinaryPrimitives.ReadSingleLittleEndian(span.Slice(offset + 4, 4));
            float z = BinaryPrimitives.ReadSingleLittleEndian(span.Slice(offset + 8, 4));
            vertices[i] = new Vector3(x, y, z);
        }

        return vertices;
    }

    private static ushort[] DecodeMirrorIndex()
    {
        byte[] bytes = Convert.FromBase64String(MirrorIndexBase64);
        var indices = new ushort[VertexCount];
        ReadOnlySpan<byte> span = bytes;
        for (int i = 0; i < VertexCount; i++)
        {
            indices[i] = BinaryPrimitives.ReadUInt16LittleEndian(span.Slice(i * 2, 2));
        }

        return indices;
    }

    private static float ComputeProcrustesWeightSum()
    {
        double sum = 0.0;
        for (int i = 0; i < ProcrustesBasisBacking.Length; i++)
        {
            sum += ProcrustesBasisBacking[i].Weight;
        }

        return (float)sum;
    }

    private static int[] BuildTrackedLandmarkIndices()
    {
        var set = new SortedSet<int>();

        static void AddAll(SortedSet<int> target, int[] items)
        {
            for (int i = 0; i < items.Length; i++)
            {
                int idx = items[i];
                target.Add(idx);
                target.Add(MirrorIndexBacking[idx]);
            }
        }

        AddAll(set, LipsCornerSubset);
        AddAll(set, LipsOuterUpperSubset);
        AddAll(set, LipsInnerUpperSubset);
        AddAll(set, LipsOuterLowerSubset);
        AddAll(set, LipsInnerLowerSubset);
        AddAll(set, ChinSubset);
        AddAll(set, BrowsSubset);
        AddAll(set, CheeksSubset);
        AddAll(set, NoseSubset);
        AddAll(set, LeftIrisIndicesBacking);
        AddAll(set, RightIrisIndicesBacking);
        AddAll(set,
        [
            EyeRightUpper, EyeRightLower, EyeRightOuter, EyeRightInner,
            EyeLeftUpper, EyeLeftLower, EyeLeftOuter, EyeLeftInner,
            BrowRightOuter, BrowRightMid, BrowRightInner,
            BrowLeftOuter, BrowLeftMid, BrowLeftInner,
            CornerRight, CornerLeft,
            UpperLipIn, UpperLipInLeft, UpperLipInRight, UpperLipOut,
            LowerLipIn, LowerLipInLeft, LowerLipInRight, LowerLipOut,
            FrontChin, Chin, NoseBase,
        ]);

        var result = new int[set.Count];
        set.CopyTo(result);
        return result;
    }

    private static bool[] BuildLipLandmarkMask()
    {
        var mask = new bool[VertexCount];
        MarkSubset(mask, LipsCornerSubset);
        MarkSubset(mask, LipsOuterUpperSubset);
        MarkSubset(mask, LipsInnerUpperSubset);
        MarkSubset(mask, LipsOuterLowerSubset);
        MarkSubset(mask, LipsInnerLowerSubset);
        return mask;
    }

    private static bool[] BuildSpeechLandmarkMask()
    {
        bool[] mask = BuildLipLandmarkMask();
        MarkSubset(mask, ChinSubset);
        MarkSubset(mask,
        [
            FrontChin, Chin,
            UpperLipIn, UpperLipInLeft, UpperLipInRight,
            LowerLipIn, LowerLipInLeft, LowerLipInRight,
        ]);
        return mask;
    }

    private static void MarkSubset(bool[] mask, int[] items)
    {
        for (int i = 0; i < items.Length; i++)
        {
            int idx = items[i];
            mask[idx] = true;
            mask[MirrorIndexBacking[idx]] = true;
        }
    }
}
