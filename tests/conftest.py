import pandas as pd
import pytest

from social_media_academics import data, features


@pytest.fixture(scope="session")
def raw() -> pd.DataFrame:
    return data.load_raw()


@pytest.fixture(scope="session")
def prepared(raw) -> pd.DataFrame:
    return features.build_features(data.clean(raw))
