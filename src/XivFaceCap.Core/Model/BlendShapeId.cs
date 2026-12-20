using System.Collections.ObjectModel;

namespace XivFaceCap.Core.Model;

/// <summary>
/// Canonical 52 Apple ARKit facial blendshape identifiers in alphabetical order.
/// </summary>
public enum BlendShapeId
{
    BrowDownLeft = 0,
    BrowDownRight = 1,
    BrowInnerUp = 2,
    BrowOuterUpLeft = 3,
    BrowOuterUpRight = 4,
    CheekPuff = 5,
    CheekSquintLeft = 6,
    CheekSquintRight = 7,
    EyeBlinkLeft = 8,
    EyeBlinkRight = 9,
    EyeLookDownLeft = 10,
    EyeLookDownRight = 11,
    EyeLookInLeft = 12,
    EyeLookInRight = 13,
    EyeLookOutLeft = 14,
    EyeLookOutRight = 15,
    EyeLookUpLeft = 16,
    EyeLookUpRight = 17,
    EyeSquintLeft = 18,
    EyeSquintRight = 19,
    EyeWideLeft = 20,
    EyeWideRight = 21,
    JawForward = 22,
    JawLeft = 23,
    JawOpen = 24,
    JawRight = 25,
    MouthClose = 26,
    MouthDimpleLeft = 27,
    MouthDimpleRight = 28,
    MouthFrownLeft = 29,
    MouthFrownRight = 30,
    MouthFunnel = 31,
    MouthLeft = 32,
    MouthLowerDownLeft = 33,
    MouthLowerDownRight = 34,
    MouthPressLeft = 35,
    MouthPressRight = 36,
    MouthPucker = 37,
    MouthRight = 38,
    MouthRollLower = 39,
    MouthRollUpper = 40,
    MouthShrugLower = 41,
    MouthShrugUpper = 42,
    MouthSmileLeft = 43,
    MouthSmileRight = 44,
    MouthStretchLeft = 45,
    MouthStretchRight = 46,
    MouthUpperUpLeft = 47,
    MouthUpperUpRight = 48,
    NoseSneerLeft = 49,
    NoseSneerRight = 50,
    TongueOut = 51,
}

/// <summary>
/// Bidirectional lookup helpers for the 52 canonical camelCase ARKit blendshape names.
/// </summary>
public static class BlendShapeNames
{
    public const int Count = 52;

    private static readonly string[] Names =
    [
        "browDownLeft",
        "browDownRight",
        "browInnerUp",
        "browOuterUpLeft",
        "browOuterUpRight",
        "cheekPuff",
        "cheekSquintLeft",
        "cheekSquintRight",
        "eyeBlinkLeft",
        "eyeBlinkRight",
        "eyeLookDownLeft",
        "eyeLookDownRight",
        "eyeLookInLeft",
        "eyeLookInRight",
        "eyeLookOutLeft",
        "eyeLookOutRight",
        "eyeLookUpLeft",
        "eyeLookUpRight",
        "eyeSquintLeft",
        "eyeSquintRight",
        "eyeWideLeft",
        "eyeWideRight",
        "jawForward",
        "jawLeft",
        "jawOpen",
        "jawRight",
        "mouthClose",
        "mouthDimpleLeft",
        "mouthDimpleRight",
        "mouthFrownLeft",
        "mouthFrownRight",
        "mouthFunnel",
        "mouthLeft",
        "mouthLowerDownLeft",
        "mouthLowerDownRight",
        "mouthPressLeft",
        "mouthPressRight",
        "mouthPucker",
        "mouthRight",
        "mouthRollLower",
        "mouthRollUpper",
        "mouthShrugLower",
        "mouthShrugUpper",
        "mouthSmileLeft",
        "mouthSmileRight",
        "mouthStretchLeft",
        "mouthStretchRight",
        "mouthUpperUpLeft",
        "mouthUpperUpRight",
        "noseSneerLeft",
        "noseSneerRight",
        "tongueOut",
    ];

    private static readonly ReadOnlyCollection<string> ReadOnlyNames = Array.AsReadOnly(Names);
    private static readonly Dictionary<string, BlendShapeId> ExactMap = BuildMap(StringComparer.Ordinal);
    private static readonly Dictionary<string, BlendShapeId> CaseInsensitiveMap = BuildMap(StringComparer.OrdinalIgnoreCase);

    public static IReadOnlyList<string> CanonicalNames => ReadOnlyNames;

    public static string ToCanonicalName(BlendShapeId id)
    {
        var index = (int)id;
        if ((uint)index >= Count)
        {
            throw new ArgumentOutOfRangeException(nameof(id), id, $"BlendShapeId must be between 0 and {Count - 1}.");
        }

        return Names[index];
    }

    public static bool TryParse(string? name, out BlendShapeId id)
    {
        if (string.IsNullOrEmpty(name))
        {
            id = default;
            return false;
        }

        return ExactMap.TryGetValue(name, out id);
    }

    public static bool TryParseIgnoreCase(string? name, out BlendShapeId id)
    {
        if (string.IsNullOrEmpty(name))
        {
            id = default;
            return false;
        }

        return CaseInsensitiveMap.TryGetValue(name, out id);
    }

    private static Dictionary<string, BlendShapeId> BuildMap(StringComparer comparer)
    {
        var map = new Dictionary<string, BlendShapeId>(Count, comparer);
        for (var i = 0; i < Count; i++)
        {
            map[Names[i]] = (BlendShapeId)i;
        }

        return map;
    }
}
