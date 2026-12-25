using System.Buffers.Binary;
using System.Numerics;

namespace XivFaceCap.Core.Processing;

/// <summary>
/// Canonical 468-vertex neutral face geometry, Procrustes alignment weights, symmetric vertex
/// mirroring table, and anatomical landmark subsets matching Posegraph's geometric face rig.
/// </summary>
/// <remarks>
/// Attributions:
/// <list type="bullet">
/// <item><description>
/// <c>NeutralVerticesBase64</c>: typical neutral face median (<c>face_neutral.npy</c>, 468x3 cm) from
/// extrant/Posegraph (MIT License).
/// </description></item>
/// <item><description>
/// <c>ProcrustesBasis</c> and <c>MirrorIndexBase64</c>: derived from
/// <c>geometry_pipeline_metadata_landmarks.pbtxt</c> in google-ai-edge/mediapipe (Apache-2.0 License).
/// </description></item>
/// </list>
/// Coordinate convention: +X = subject's left, +Y = up, +Z = forward toward camera (centimeters).
/// </remarks>
public static class CanonicalFaceData
{
    public const int VertexCount = 468;

    public const int EyeRightUpper = 159;
    public const int EyeRightLower = 145;
    public const int EyeRightOuter = 33;
    public const int EyeRightInner = 133;

    public const int EyeLeftUpper = 386;
    public const int EyeLeftLower = 374;
    public const int EyeLeftOuter = 263;
    public const int EyeLeftInner = 362;

    public const int BrowRightOuter = 70;
    public const int BrowRightMid = 105;
    public const int BrowRightInner = 107;

    public const int BrowLeftOuter = 300;
    public const int BrowLeftMid = 334;
    public const int BrowLeftInner = 336;

    public const int CornerRight = 61;
    public const int CornerLeft = 291;

    public const int UpperLipIn = 13;
    public const int UpperLipOut = 0;
    public const int LowerLipIn = 14;
    public const int LowerLipOut = 17;
    public const int Chin = 152;
    public const int NoseBase = 2;

    private const string NeutralVerticesBase64 =
        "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";

    private const string MirrorIndexBase64 =
        "AAABAAIA+AAEAAUABgD5AAgACQAKAAsADAANAA4ADwAQABEAEgATAPoA+wD8AP0A/gD/AAABAQECAQMBBAEFAQYBBwEIAQkBCgEL" +
        "AQwBDQEOAQ8BEAERARIBEwEUARUBFgEXARgBGQEaARsBHAEdAR4BHwEgASEBIgEjASQBJQEmAScBKAEpASoBKwEsAS0BLgEvATAB" +
        "MQEyATMBNAE1ATYBNwE4ATkBOgE7ATwBPQE+AT8BQAFBAUIBQwFeAEQBRQFGAUcBSAFJAUoBSwFMAU0BTgFPAVABUQFSAVMBVAFV" +
        "AVYBVwFYAVkBWgFbAVwBXQFeAV8BYAFhAWIBYwFkAWUBZgFnAWgBaQFqAWsBbAFtAW4BbwFwAXEBcgFzAXQBdQF2AXcBeAF5AXoB" +
        "ewGXAJgAfAF9AX4BfwGAAYEBggGDAYQBhQGGAaQAhwGIAYkBqACKAYsBjAGNAY4BjwGvAJABkQGSAZMBlAGVAZYBlwGYAZkBmgGb" +
        "AZwBnQGeAZ8BoAGhAaIBwwCjAcUApAHHAMgApQGmAacBqAGpAaoBqwGsAa0BrgGvAbABsQGyAbMBtAG1AbYBtwG4AbkBugG7AbwB" +
        "vQG+Ab8BwAHBAcIBwwHEAcUBxgHHAcgByQHKAcsBzAHNAc4BzwHQAdEB0gHTAQMABwAUABUAFgAXABgAGQAaABsAHAAdAB4AHwAg" +
        "ACEAIgAjACQAJQAmACcAKAApACoAKwAsAC0ALgAvADAAMQAyADMANAA1ADYANwA4ADkAOgA7ADwAPQA+AD8AQABBAEIAQwBEAEUA" +
        "RgBHAEgASQBKAEsATABNAE4ATwBQAFEAUgBTAFQAVQBWAFcAWABZAFoAWwBcAF0AXwBgAGEAYgBjAGQAZQBmAGcAaABpAGoAawBs" +
        "AG0AbgBvAHAAcQByAHMAdAB1AHYAdwB4AHkAegB7AHwAfQB+AH8AgACBAIIAgwCEAIUAhgCHAIgAiQCKAIsAjACNAI4AjwCQAJEA" +
        "kgCTAJQAlQCWAJkAmgCbAJwAnQCeAJ8AoAChAKIAowClAKYApwCpAKoAqwCsAK0ArgCwALEAsgCzALQAtQC2ALcAuAC5ALoAuwC8" +
        "AL0AvgC/AMAAwQDCAMQAxgDJAMoAywDMAM0AzgDPANAA0QDSANMA1ADVANYA1wDYANkA2gDbANwA3QDeAN8A4ADhAOIA4wDkAOUA" +
        "5gDnAOgA6QDqAOsA7ADtAO4A7wDwAPEA8gDzAPQA9QD2APcA";

    private static readonly Vector3[] NeutralVerticesBacking = DecodeNeutralVertices();
    private static readonly ushort[] MirrorIndexBacking = DecodeMirrorIndex();

    private static readonly (int LandmarkId, float Weight)[] ProcrustesBasisBacking =
    [
        (4, 0.070909939706326f),
        (6, 0.032100144773722f),
        (10, 0.008446550928056f),
        (33, 0.058724168688059f),
        (54, 0.007667080033571f),
        (67, 0.009078059345484f),
        (117, 0.009791937656701f),
        (119, 0.014565368182957f),
        (121, 0.018591361120343f),
        (127, 0.005197994410992f),
        (129, 0.120625205338001f),
        (132, 0.005560018587857f),
        (133, 0.05328618362546f),
        (136, 0.066890455782413f),
        (143, 0.014816547743976f),
        (147, 0.014262833632529f),
        (198, 0.025462191551924f),
        (205, 0.047252278774977f),
        (263, 0.058724168688059f),
        (284, 0.007667080033571f),
        (297, 0.009078059345484f),
        (346, 0.009791937656701f),
        (348, 0.014565368182957f),
        (350, 0.018591361120343f),
        (356, 0.005197994410992f),
        (358, 0.120625205338001f),
        (361, 0.005560018587857f),
        (362, 0.05328618362546f),
        (365, 0.066890455782413f),
        (372, 0.014816547743976f),
        (376, 0.014262833632529f),
        (420, 0.025462191551924f),
        (425, 0.047252278774977f),
    ];

    private static readonly int[] LipsSubset =
    [
        61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409,
        78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 191, 80, 81, 82, 13, 312, 311, 310, 415,
    ];

    private static readonly int[] LipsUpperSubset =
    [
        61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 191, 80, 81, 82, 13, 312, 311, 310, 415,
    ];

    private static readonly int[] LipsLowerSubset =
    [
        61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 95, 88, 178, 87, 14, 317, 402, 318, 324,
    ];

    private static readonly int[] LipsLowerAndChinSubset =
    [
        61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 95, 88, 178, 87, 14, 317, 402, 318, 324,
        202, 204, 210, 211, 32, 194, 422, 424, 430, 431, 262, 418, 200, 199, 175, 18,
    ];

    private static readonly int[] BrowsSubset =
    [
        70, 63, 105, 66, 107, 46, 53, 52, 65, 55, 300, 293, 334, 296, 336, 276, 283, 282, 295, 285, 9, 8, 168,
    ];

    private static readonly int[] CheeksSubset =
    [
        50, 101, 118, 117, 123, 147, 187, 205, 36, 206, 216, 207, 212, 214, 192,
        280, 330, 347, 346, 352, 376, 411, 425, 266, 426, 436, 427, 432, 434, 416,
    ];

    private static readonly int[] NoseSubset =
    [
        48, 64, 98, 97, 99, 240, 235, 219, 278, 294, 327, 326, 328, 460, 455, 439,
    ];

    private static readonly int[] TrackedLandmarkIndicesBacking = BuildTrackedLandmarkIndices();

    public static ReadOnlySpan<Vector3> NeutralVertices => NeutralVerticesBacking;

    public static ReadOnlySpan<ushort> MirrorIndex => MirrorIndexBacking;

    public static ReadOnlySpan<(int LandmarkId, float Weight)> ProcrustesBasis => ProcrustesBasisBacking;

    public static float ProcrustesWeightSum { get; } = ComputeProcrustesWeightSum();

    public static ReadOnlySpan<int> TrackedLandmarkIndices => TrackedLandmarkIndicesBacking;

    public static bool TryGetFollowCandidates(string? boneCoreName, out ReadOnlySpan<int> candidates)
    {
        switch (boneCoreName)
        {
            case "uslip":
            case "dslip":
                candidates = LipsSubset;
                return true;
            case "ulip_01":
            case "umlip_01":
                candidates = LipsUpperSubset;
                return true;
            case "dlip_01":
            case "dmlip_01":
                candidates = LipsLowerSubset;
                return true;
            case "dmemoto":
                candidates = LipsLowerAndChinSubset;
                return true;
            case "mayu":
            case "mmayu":
            case "miken_01":
            case "dmiken":
                candidates = BrowsSubset;
                return true;
            case "hoho":
            case "shoho":
            case "dhoho":
                candidates = CheeksSubset;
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

        AddAll(set, LipsSubset);
        AddAll(set, LipsLowerAndChinSubset);
        AddAll(set, BrowsSubset);
        AddAll(set, CheeksSubset);
        AddAll(set, NoseSubset);
        AddAll(set,
        [
            EyeRightUpper, EyeRightLower, EyeRightOuter, EyeRightInner,
            EyeLeftUpper, EyeLeftLower, EyeLeftOuter, EyeLeftInner,
            BrowRightOuter, BrowRightMid, BrowRightInner,
            BrowLeftOuter, BrowLeftMid, BrowLeftInner,
            CornerRight, CornerLeft,
            UpperLipIn, UpperLipOut, LowerLipIn, LowerLipOut, Chin, NoseBase,
        ]);

        var result = new int[set.Count];
        set.CopyTo(result);
        return result;
    }
}
