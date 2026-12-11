"""CC0 field recordings used by the soundtrack, fetched on first use into assets/audio/.

Every source is a Freesound upload released under CC0 1.0 (Creative Commons Zero, public domain dedication). The
code downloads Freesound's public high-quality Ogg Vorbis preview of each (about 190 kb/s), which needs no account
or API key; the final soundtrack is AAC, so the preview's lossy coding is not the limiting factor. Each file is
checked against its recorded SHA-256 so a changed upload fails loudly instead of silently changing the mix.
"""

from __future__ import annotations

import hashlib
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 48000
ASSET_DIR = Path(__file__).resolve().parent.parent / "assets" / "audio" / "freesound"
LICENCE = "CC0 1.0"


@dataclass(frozen=True)
class Source:
    key: str
    sound_id: int
    author: str
    title: str
    preview_url: str
    sha256: str
    note: str = ""

    @property
    def page(self) -> str:
        return f"https://freesound.org/s/{self.sound_id}/"

    @property
    def path(self) -> Path:
        return ASSET_DIR / f"{self.sound_id}_{self.key}.ogg"


def _fs(key: str, sid: int, user_id: int, author: str, title: str, sha256: str, note: str = "") -> Source:
    url = f"https://cdn.freesound.org/previews/{sid // 1000}/{sid}_{user_id}-hq.ogg"
    return Source(key, sid, author, title, url, sha256, note)


SOURCES: dict[str, Source] = {s.key: s for s in (
    _fs("bow_bells", 431844, 7114736, "jlm5040", "Church Bells - Bow Bells.wav",
        "83614be1f81744f6d0957ca949b399ea15da7f9b9423cf287cfa8f252ccb5188",
        "St Mary-le-Bow's twelve bells ringing Stedman Cinques, recorded in the spire"),
    _fs("granite_channel", 830482, 15729518, "pnwheeler", "Water flowing across sculpted granite channel",
        "62525e9a37bc71eed0fa7d126d5ec86b982966043705a0da666112e5a54eab91",
        "Diana Memorial Fountain, Hyde Park: water over carved granite (the Walbrook)"),
    _fs("parakeets_london", 395617, 4298084, "BeeProductive", "Parakeets.wav",
        "b53106e041d6425962c2b73bb8e31d738f82c908e593ab5996b408b976532c0a",
        "ring-necked parakeets in London"),
    _fs("parakeets_bcn", 384525, 7181592, "UrbanSoundBcn", "cotorra_kramer_vr.wav",
        "6c75861fbd6e9b03ac9d5c09986b3e5b02579df5131e68217256bb4559f9aacd",
        "rose-ringed parakeets in Parc de la Ciutadella, Barcelona"),
    _fs("pigeon_close", 701282, 1629501, "5ro4", "pigeon walking and cooing.wav",
        "4a924e4bd298f4596fb067d4e1f283b0a62e23a81f7997d737e15d1976e4e9bb"),
    _fs("steps_stone", 784301, 16752880, "SecureSubset", "Footsteps on Stone - Variations",
        "6bc9b2c89195209e7036bcfa1bb3747328373176e430f32056cc6d410a63e721"),
    _fs("steps_slabs", 868548, 16708836, "SiriusS19YT", "Footsteps on Old Concrete Slabs",
        "f7390f386156666ae66e186d5ad62802823b9669bfdd305df829d301dc6e3c09"),
    _fs("steps_gravel", 750797, 1326393, "simonjeffery13", "Gravel Footsteps 1",
        "59c8133d654380e1b87872301a3bce4c586668365c08503577354d9e5017aefc"),
    _fs("steps_gravel2", 854495, 7157894, "seroutonin--deprived",
        "Isolated footstep sounds on gravel // Walking on rough gravel road // 18 takes",
        "2f383d88ccdce10175d8658a0e7bc2687823cb4a2fc83cbb173118739e082f4f"),
    _fs("swift_calls", 478455, 2247456, "Kinoton", "Isolated Swift Calls",
        "00f7458c3132147afd0f21f811c00e9fb6e80159f8acfee3e411a83eefb9fbe9"),
    _fs("drinking_fountain", 154846, 2592501, "pawsound", "drinking water fountain.wav",
        "0a8c20c1b9a8ced42c66d9126c37fa1fd4e2af7037764eedcc838dc5ea232773"),
    _fs("walla_outdoor", 478248, 300738, "brunoboselli", "Outdoors Walla",
        "ef1d4ec2bfd4eb36a6b5fa6b698346c33eb697df44ee355ed2b187ecd7232dac"),
    _fs("walla_exterior", 634880, 300738, "brunoboselli", "Generic Exterior Walla",
        "f397f4277f6741511b90244ecd5a9e3a3d5f0647fdd76f7e20bfff514652033c"),
    _fs("main_street", 338031, 4536481, "Alcappuccino", "Gibraltar Main Street",
        "ddc3cb19926094b680b06c240b1dca5703f942ab8e0aab6acddf31365a1bc4c4",
        "pedestrianised street, tourists chatting, artificial-head recording"),
    _fs("park_passers", 551547, 661106, "anthonyec", "271220_walking_past_people_in_park.WAV",
        "4690d32104fba132eacb7068a7e790c2cd68b334b189ab7a38c6d4db61eea1a7",
        "walking past people in a park, overhearing their conversations"),
    _fs("greenwich_market", 252697, 623488, "blaukreuz", "140802_Greenwich_FoodMarket_F.wav",
        "097ce224d1ed0a8cf1fe5d446f22d35c899fade8d7a53b94bf12593ba34efab2",
        "Greenwich food market: a London crowd in a covered arcade"),
    _fs("quiet_street", 689548, 13504080, "xkeril", "Quiet and calm street (Switzerland)",
        "bcea84e2ff8a545c68bce0f03094b8d463fc5a793dfd7b22fec5b2407f68d1f5"),
    _fs("cafe_terrace", 260945, 4720629, "Splifffy", "Outdoor cafe in university",
        "5c8a84b9798e37ac7813a2e032d50ce5dd26606cadc58ec6a9064f73bb4bd50d"),
    _fs("bike_setts", 528158, 3562198, "gecop", "cobblestones.wav",
        "da04fd396b1eae2fc5eb0abb4c94598afbe65d7e78fb3697d66b23d63ea63a9e",
        "a bicycle ridden over cobblestones"),
    _fs("bike_bells", 383631, 4067257, "newagesoup", "bicycle-bell_19.wav",
        "76ee37ee30d3a911468734618bf49366503f0894e00a501b482318c1d8cb3c48"),
    _fs("bike_bell2", 405572, 5197114, "lechufly", "Bicycle ring bell",
        "d2b7e6054716f6d967d5f2607892307c31f14a7c3f7bd51999e3645b1b5152ee"),
)}


def fetch(src: Source) -> Path:
    """Download `src` into assets/ on first use and check its hash."""
    path = src.path
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(src.preview_url, headers={"User-Agent": "london2300-soundtrack"})
        for attempt in range(4):
            try:
                data = urllib.request.urlopen(req, timeout=120).read()
                break
            except (urllib.error.URLError, TimeoutError):
                if attempt == 3:
                    raise
                time.sleep(5.0 * (attempt + 1))
        tmp = path.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.rename(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if src.sha256 and digest != src.sha256:
        raise RuntimeError(f"{path.name}: SHA-256 {digest} does not match the recorded {src.sha256}; "
                           f"the upload at {src.page} has changed")
    return path


@lru_cache(maxsize=None)
def load(key: str) -> np.ndarray:
    """A source as float32 stereo (N, 2) at 48 kHz."""
    src = SOURCES[key]
    data, sr = sf.read(fetch(src), dtype="float32", always_2d=True)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    if sr != SR:
        g = np.gcd(int(sr), SR)
        data = resample_poly(data, SR // g, int(sr) // g, axis=0).astype(np.float32)
    data.setflags(write=False)
    return data
