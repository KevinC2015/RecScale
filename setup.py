# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# pyre-unsafe

from setuptools import find_namespace_packages, setup

setup(
    name="looprec",
    version="0.1.0",
    description="LoopRec: depth-recurrent (loop + loop-LoRA) sequential recommenders "
    "on HSTU and Mamba-2 backbones.",
    packages=find_namespace_packages(
        include=[
            "generative_recommenders",
            "generative_recommenders.modules",
            "generative_recommenders.ops",
            "generative_recommenders.ops.cutedsl",
            "generative_recommenders.ops.pytorch",
            "generative_recommenders.ops.triton",
            "generative_recommenders.research",
            "generative_recommenders.research.data",
            "generative_recommenders.research.indexing",
            "generative_recommenders.research.modeling",
            "generative_recommenders.research.modeling.sequential",
            "generative_recommenders.research.modeling.sequential.losses",
            "generative_recommenders.research.rails",
            "generative_recommenders.research.rails.indexing",
            "generative_recommenders.research.rails.similarities",
            "generative_recommenders.research.rails.similarities.mol",
            "generative_recommenders.research.trainer",
        ],
        exclude=[
            "generative_recommenders.modules.tests",
            "generative_recommenders.ops.tests",
            "generative_recommenders.ops.benchmarks",
            "generative_recommenders.ops.cpp",
            "generative_recommenders.ops.cpp.*",
        ],
    ),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.6.0",
        "fbgemm_gpu>=1.1.0",
        "torchrec>=1.1.0",
        "gin_config>=0.5.0",
        "pandas>=2.2.0",
        "tensorboard>=2.19.0",
        "click",
        "matplotlib",
    ],
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    # TODO: update to your GitHub repository URL before publishing
    url="https://github.com/<your-username>/loopRec",
    license="Apache-2.0",
)
