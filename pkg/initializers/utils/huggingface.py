# Copyright The Kubeflow Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""HuggingFace Hub utilities."""

from typing import Optional

import huggingface_hub


def resolve_commit(repo_id: str, repo_type: str) -> Optional[str]:
    """Return the commit the default branch of the repo points to.

    When snapshot_download cannot reach the repo, it returns a non-empty local_dir as
    if the download had succeeded. The initializer volume can hold an interrupted
    download or another repo, so contact the Hub first and let its error propagate.
    Users who set HF_HUB_OFFLINE ask for the local files, so nothing is resolved then.
    """
    if huggingface_hub.constants.HF_HUB_OFFLINE:
        return None

    return huggingface_hub.repo_info(repo_id, repo_type=repo_type).sha
