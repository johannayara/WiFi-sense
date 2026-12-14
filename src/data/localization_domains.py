"""Named source and target profiles for localization transfer experiments."""

from configs.preset import preset
from src.data.hwild import room_names as hwild_room_names

LOCALIZATION_PROFILES = ("wimans", "wimans_synth", "anywhere", "hwild", "mix")


def localization_profile_rooms(var_profile):
    """Resolve a localization profile into explicit room keys."""
    if var_profile == "hwild":
        return hwild_room_names()
    if var_profile == "wimans":
        return list(preset["data"]["environment"])
    if var_profile == "wimans_synth":
        var_suffix = (preset["data"].get("synth_wimans") or {}).get("suffix", "_synth")
        if not (preset["data"].get("synth_wimans") or {}).get("enabled"):
            return []
        return [var_room + var_suffix for var_room in preset["data"]["environment"]]
    if var_profile == "anywhere":
        return ["anywhere"] if (preset["data"].get("synth_wimans") or {}).get("anywhere") else []
    if var_profile == "mix":
        return hwild_room_names() + localization_profile_rooms("wimans")
    raise ValueError(f"unknown localization profile {var_profile!r}; "
                     f"choose from {LOCALIZATION_PROFILES}")


def configure_localization_profiles(var_profiles):
    """Enable the optional synthetic source when a selected profile requires it."""
    if "wimans_synth" in var_profiles:
        preset["data"]["synth_wimans"]["enabled"] = True
    for var_profile in var_profiles:
        if var_profile == "wimans_synth" and not localization_profile_rooms(var_profile):
            raise ValueError("wimans_synth profile has no configured synthetic rooms")
        if var_profile == "anywhere" and not localization_profile_rooms(var_profile):
            raise ValueError("anywhere profile is disabled in preset['data']['synth_wimans']")
