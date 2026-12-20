using System.Numerics;

namespace XivFaceCap.Core.Model;

/// <summary>
/// Metadata and rest local transform captured for a single skeleton bone.
/// </summary>
public readonly record struct ScannedBoneInfo(
    int Index,
    string Name,
    int ParentIndex,
    Vector3 RestTranslation,
    Quaternion RestRotation,
    Vector3 RestScale);
