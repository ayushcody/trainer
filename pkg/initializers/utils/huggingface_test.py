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

from unittest.mock import MagicMock, patch

import pkg.initializers.utils.huggingface as hf_utils


def test_resolve_commit():
    with patch(
        "huggingface_hub.repo_info", return_value=MagicMock(sha="abc123")
    ) as mock_repo_info:
        assert hf_utils.resolve_commit("org/repo", "dataset") == "abc123"
        mock_repo_info.assert_called_once_with("org/repo", repo_type="dataset")


def test_resolve_commit_offline():
    """HF_HUB_OFFLINE keeps using the files that are already on the volume."""
    with patch("huggingface_hub.constants.HF_HUB_OFFLINE", True), patch(
        "huggingface_hub.repo_info"
    ) as mock_repo_info:
        assert hf_utils.resolve_commit("org/repo", "model") is None
        mock_repo_info.assert_not_called()
