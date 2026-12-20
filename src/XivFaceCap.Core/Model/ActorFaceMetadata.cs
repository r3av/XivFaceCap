namespace XivFaceCap.Core.Model;

/// <summary>
/// Basic actor identity and scale metadata used for profile matching and translation normalization.
/// </summary>
public readonly record struct ActorFaceMetadata(
    uint ObjectId,
    byte RaceId,
    byte TribeId,
    byte Gender,
    byte HeadId,
    float HeadScale)
{
    public static ActorFaceMetadata Default { get; } = new(0u, 0, 0, 0, 0, 1.0f);
}
