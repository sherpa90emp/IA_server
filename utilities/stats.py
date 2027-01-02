import glob
import os
import re

def get_linux_sysfs():
    stats = {}

    for card_path in sorted(glob.glob("/sys/class/drm/card[0-9]")):
        card_name = os.path.basename(card_path)
        device_path = os.path.join(card_path, "device")

        temp_c = None
        temp_files = glob.glob(os.path.join(device_path, "hwmon/hwmon*/temp*_input"))
        if temp_files:
            with open(temp_files[0], "r") as f:
                temp_c = int(f.read().strip()) / 1000.0

        vram_used_mb = None
        pci = os.path.basename(os.path.realpath(device_path))
        units = {"KiB": 1024, "MiB": 1024**2, "GiB": 1024**3}
        clients = {}

        for path in glob.glob("/proc/[0-9]*/fdinfo/*"):
            try:
                with open(path) as f:
                    info = dict(line.split(":", 1) for line in f if ":" in line)
            except OSError:
                continue

            if info.get("drm-pdev", "").strip() != pci:
                continue

            mem = info.get("drm-resident-vram0", "").split()
            if mem:
                factor = units[mem[1]] if len(mem) > 1 else 1
                clients[info.get("drm-client-id", path).strip()] = int(mem[0]) * factor

        if clients:
            vram_used_mb = round(sum(clients.values()) / 1024**2, 1)

        stats[card_name] = {
            "vram_used_mb": vram_used_mb,
            "temp_c": temp_c
        }

    return stats
