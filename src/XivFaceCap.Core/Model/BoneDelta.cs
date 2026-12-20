using System.Numerics;

namespace XivFaceCap.Core.Model;

/// <summary>
/// Local bone transform delta relative to an actor's neutral rest pose.
/// </summary>
public readonly record struct BoneDelta(
    string BoneName,
    Vector3 TranslationDelta,
    Quaternion RotationDelta);
