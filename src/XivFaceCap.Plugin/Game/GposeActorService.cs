using Dalamud.Game.ClientState.Objects.Types;
using Dalamud.Plugin.Services;
using XivFaceCap.Core.Model;

namespace XivFaceCap.Plugin.Game;

/// <summary>
/// Resolved live GPose actor metadata without exposing raw native pointers.
/// </summary>
public sealed record ResolvedGposeActor(
    nint Address,
    uint EntityId,
    string Name,
    ActorFaceMetadata Metadata,
    bool IsLocalPlayer);

/// <summary>
/// Resolves the active GPose target actor using Dalamud API 15 services.
/// </summary>
public sealed class GposeActorService
{
    private readonly IClientState _clientState;
    private readonly ITargetManager _targetManager;
    private readonly IObjectTable _objectTable;
    private readonly IPlayerState _playerState;

    public GposeActorService(
        IClientState clientState,
        ITargetManager targetManager,
        IObjectTable objectTable,
        IPlayerState playerState)
    {
        ArgumentNullException.ThrowIfNull(clientState);
        ArgumentNullException.ThrowIfNull(targetManager);
        ArgumentNullException.ThrowIfNull(objectTable);
        ArgumentNullException.ThrowIfNull(playerState);

        _clientState = clientState;
        _targetManager = targetManager;
        _objectTable = objectTable;
        _playerState = playerState;
    }

    public bool IsGPosing => _clientState.IsGPosing;

    public bool IsLocalPlayerLoaded => _playerState.IsLoaded;

    public ResolvedGposeActor? GetTargetActor()
    {
        if (!_clientState.IsGPosing)
        {
            return null;
        }

        IGameObject? actor = FirstValidActor(_targetManager.GPoseTarget)
            ?? FirstValidActor(_targetManager.Target)
            ?? FirstValidActor(_objectTable.LocalPlayer);
        if (actor is null)
        {
            return null;
        }

        string name = actor.Name.TextValue ?? string.Empty;
        byte raceId = 0;
        byte tribeId = 0;
        byte gender = 0;
        byte headId = 0;

        if (actor is ICharacter character && character.CustomizeData is { } customize)
        {
            raceId = customize.Race;
            tribeId = customize.Tribe;
            gender = customize.Sex;
            headId = customize.Face;
        }

        var metadata = new ActorFaceMetadata(
            ObjectId: actor.EntityId,
            RaceId: raceId,
            TribeId: tribeId,
            Gender: gender,
            HeadId: headId,
            HeadScale: 1.0f);

        bool isLocalPlayer = _playerState.IsLoaded
            && actor.EntityId != 0
            && actor.EntityId == _playerState.EntityId;

        return new ResolvedGposeActor(
            actor.Address,
            actor.EntityId,
            name,
            metadata,
            isLocalPlayer);
    }

    private static IGameObject? FirstValidActor(IGameObject? candidate)
    {
        return candidate is not null && candidate.IsValid() && candidate.Address != nint.Zero
            ? candidate
            : null;
    }
}
