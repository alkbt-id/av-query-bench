"""Build an offline synthetic inventory from the original labeled templates."""

from collections import defaultdict
import json
from pathlib import Path
from random import Random

SEED = 20261219
COPIES_PER_TEMPLATE = 1250
DATA_DIR = Path(__file__).resolve().parent / "data"

# Some templates already contain every eligible source app in their profile.
# These extra candidates give those profiles enough room for three swaps.
SUPPLEMENTAL_APPS = {
    "development": {"Eclipse IDE", "IntelliJ IDEA", "Visual Studio Code"},
    "engineering": {"Blender", "Inkscape", "LibreCAD"},
    "support": {"FastStone Image Viewer", "Greenshot", "PeaZip"},
}
# Only these exact source product names are eligible for removal.
BACKGROUND_APPS = frozenset("""
7-Zip
ABBYY FineReader PDF
Adobe Acrobat Reader
Adobe Bridge
Adobe Illustrator
Adobe InDesign
Adobe Photoshop
Affinity Photo 2
AutoCAD
Autodesk DWG TrueView
Autodesk Navisworks Manage
Autodesk Revit
Blender
CloudCompare
CrystalDiskInfo
DBeaver
Figma
FontBase
Foxit PDF Reader
FreeCAD
HWiNFO64
Inkscape
IrfanView
Joplin
KiCad
Krita
LibreOffice
MeshLab
Mozilla Firefox
Mozilla Thunderbird
Notepad++
OBS Studio
ONLYOFFICE Desktop Editors
PDF24 Creator
PDFsam Basic
PureRef
PrusaSlicer
QGIS
Redis Insight
Scribus
SumatraPDF
UltiMaker Cura
VLC media player
XnView MP
Zoom Workplace
pgAdmin 4
""".strip().splitlines())


def build() -> tuple[list[dict], dict[str, str]]:
    """Expand the local inventory and labels files with the fixed seed.

    Takes no parameters. Reads inventory.json (a list of workstation cards)
    and labels.json (a mapping from original ID to label fields, including
    the workstation profile).

    Returns a pair of the shuffled list of 100,000 inventory cards and a
    mapping from each synthetic ID to its original template ID. Each card
    uses the source schema, with standalone hardware and software fields.
    """
    templates = json.loads((DATA_DIR / "inventory.json").read_text())
    labels = json.loads((DATA_DIR / "labels.json").read_text())
    profiles = defaultdict(set)
    for profile, apps in SUPPLEMENTAL_APPS.items():
        profiles[profile].update(apps)
    for template in templates:
        profile = labels[template["id"]]["profile"]
        profiles[profile].update(BACKGROUND_APPS.intersection(template["software"].splitlines()))

    rng = Random(SEED)
    template_order = templates * COPIES_PER_TEMPLATE
    rng.shuffle(template_order)
    cards = []
    source_ids = {}
    backgrounds = {}
    for template in templates:
        original_id = template["id"]
        profile = labels[original_id]["profile"]
        lines = template["software"].splitlines()
        present = [index for index, app in enumerate(lines) if app in BACKGROUND_APPS]
        absent = sorted(profiles[profile].difference(lines))
        backgrounds[original_id] = lines, present, absent

    # Draw identities independently of which template a slot receives.
    identity_rng = Random(SEED + 1)
    for identity, template in zip(
        identity_rng.sample(range(1 << 48), len(template_order)), template_order
    ):
        original_id = template["id"]
        original_lines, present, absent = backgrounds[original_id]
        lines = original_lines.copy()
        swaps = rng.randint(1, min(3, len(present), len(absent)))
        for index, app in zip(rng.sample(present, swaps), rng.sample(absent, swaps)):
            lines[index] = app
        rng.shuffle(lines)

        token = f"{identity:012x}"
        card_id = f"syn-{token}"
        cards.append({
            "id": card_id,
            "name": f"SYN-WS-{token}",
            "user": f"synthetic-{token}",
            "hardware": template["hardware"].copy(),
            "software": "\n".join(lines),
        })
        source_ids[card_id] = original_id
    return cards, source_ids
