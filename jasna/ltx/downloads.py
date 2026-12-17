# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Where the LTX model files (``model_files.LTX_DOWNLOADS``) are downloaded from."""

from jasna.downloads import HF_MIRROR_ENDPOINT
from jasna.ltx.model_files import LTX_MODEL_BRANCH

LTX_DOWNLOAD_URL = f"https://huggingface.co/Kruk2/ltx-restore/resolve/{LTX_MODEL_BRANCH}"
LTX_MIRROR_URL = f"{HF_MIRROR_ENDPOINT}/Kruk2/ltx-restore/resolve/{LTX_MODEL_BRANCH}"


def ltx_sources(mirror_first: bool) -> tuple[str, str]:
    return (LTX_MIRROR_URL, LTX_DOWNLOAD_URL) if mirror_first else (LTX_DOWNLOAD_URL, LTX_MIRROR_URL)
