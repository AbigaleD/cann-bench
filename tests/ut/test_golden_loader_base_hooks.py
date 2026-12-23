#!/usr/bin/python3
# coding=utf-8

# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""
GoldenLoaderBase oracle/bench 钩子默认实现的单元测试

测试对象：kernel_eval.base.loaders.GoldenLoaderBase
核心功能：
1. 基类声明 oracle/bench 两个钩子，未覆盖的子类调用不抛 AttributeError
2. 默认返回 None，使 evaluator 的 "钩子 or plain golden" 回退路径生效
3. 支持钩子的评测集（CANN）仍以子类实现为准

背景：evaluator 在精度比对前无条件调用这两个钩子（见
tests/ut/test_reference_func_selection.py 覆盖的 _oracle_reference_func /
_bench_reference_func），而钩子此前只在 CANN 的 GoldenLoader 上定义。
"""

from kernel_eval.base.loaders import GoldenLoaderBase
from kernel_eval.benches.stanford_loader import StanfordGoldenLoader


def _bare(cls):
    """不执行 __init__ 构造实例：钩子的默认实现不依赖任何实例状态。"""
    return cls.__new__(cls)


class TestHookDefaults:
    """未覆盖钩子的子类不应在精度比对阶段抛 AttributeError"""

    def test_base_declares_both_hooks(self):
        """基类上两个钩子都存在且可调用"""
        assert callable(getattr(GoldenLoaderBase, "get_oracle_function", None))
        assert callable(getattr(GoldenLoaderBase, "get_bench_function", None))

    def test_subclass_without_override_returns_none(self):
        """非 CANN 子类（此处为 Stanford）调用钩子返回 None 而非抛异常"""
        loader = _bare(StanfordGoldenLoader)
        assert loader.get_oracle_function("level1/add") is None
        assert loader.get_bench_function("level1/add") is None

    def test_required_flag_does_not_raise(self):
        """基类无钩子可抛，required=True 时同样返回 None"""
        loader = _bare(StanfordGoldenLoader)
        assert loader.get_oracle_function("level1/add", required=True) is None
        assert loader.get_bench_function("level1/add", required=True) is None


class TestOverrideStillWins:
    """支持钩子的评测集仍走子类实现，默认实现不得遮蔽它"""

    def test_cann_loader_overrides_hooks(self):
        from kernel_eval.benches.cann_loader import GoldenLoader

        assert GoldenLoader.get_oracle_function is not GoldenLoaderBase.get_oracle_function
        assert GoldenLoader.get_bench_function is not GoldenLoaderBase.get_bench_function
