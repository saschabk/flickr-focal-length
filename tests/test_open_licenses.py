"""The licenses a shareable model may be trained on: no NonCommercial or NoDerivatives clause, nothing reserved."""
import pandas as pd

from flickrfocal.data import OPEN_LICENSES, open_license


def test_open_licenses_have_no_nc_or_nd_clause():
    for lic in OPEN_LICENSES:
        assert "NC" not in lic.split() and "-NC" not in lic and "ND" not in lic and "Reserved" not in lic, lic


def test_open_license_filter():
    df = pd.DataFrame({"license": ["CC BY 2.0", "CC BY-SA 4.0", "Public Domain Mark", "CC BY-NC 2.0",
                                   "CC BY-NC-SA 2.0", "CC BY-ND 2.0", "CC BY-NC-ND 4.0", "All Rights Reserved", None]})
    assert open_license(df).tolist() == [True, True, True, False, False, False, False, False, False]
