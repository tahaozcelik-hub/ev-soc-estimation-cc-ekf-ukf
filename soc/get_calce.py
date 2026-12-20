"""Downloads the CALCE INR 18650-20R files used in the study into veri_calce/acik/."""
import urllib.request
import zipfile
from pathlib import Path

URL = "https://web.calce.umd.edu/batteries/data/"
FILES = ["SP3_25C_IC_OCV_12_2_2015", "SP3_0C_IC_OCV_03_09_2016", "SP2_Initial_capacity_10_16_2015",
         "SP2_0C_DST", "SP2_25C_DST", "SP2_0C_FUDS", "SP2_25C_FUDS", "SP2_0C_US06", "SP2_25C_US06"]
DIR = Path(__file__).resolve().parent / "veri_calce"

for f in FILES:
    z = DIR / "zip" / f"{f}.zip"
    z.parent.mkdir(parents=True, exist_ok=True)
    if not z.exists():
        req = urllib.request.Request(URL + f + ".zip", headers={"User-Agent": "Mozilla/5.0"})
        z.write_bytes(urllib.request.urlopen(req).read())
    zipfile.ZipFile(z).extractall(DIR / "acik")
    print("ok", f)
