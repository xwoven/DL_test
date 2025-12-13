import os
import random
import shutil
from importlib.util import module_from_spec, spec_from_file_location
from os import PathLike
from typing import Callable, Dict, List, Union

import numpy as np
from omegaconf import ListConfig

from nnsmith.logging import MGEN_LOG

try:
    import pygraphviz as pgv

    HAS_PYGRAPHVIZ = True
except ImportError:
    import warnings

    warnings.warn(
        "Install pygraphviz for visualization: https://pygraphviz.github.io/documentation/stable/install.html\n"
        "Currently graph visualization is not enabled."
    )
    pgv = None
    HAS_PYGRAPHVIZ = False


from nnsmith.logging import CORE_LOG, VIZ_LOG

SEED_SETTERS = {
    "random": random.seed,
    "numpy": np.random.seed,
}


def register_seed_setter(
    name: str,
    fn: Callable[[int], None],
    overwrite=False,
):
    if not overwrite:
        assert name not in SEED_SETTERS, f"{name} is already registered"
    SEED_SETTERS[name] = fn
    CORE_LOG.debug(f"Register seed setter for {name}")


def set_seed(seed: int, names: List = None):
    if names == None:
        names = SEED_SETTERS.keys()
    for name in names:
        SEED_SETTERS[name](seed)


def mkdir(dir: os.PathLike, yes=False):
    if os.path.exists(dir):
        decision = ""
        if yes:
            decision = "y"
        while decision.lower() not in ["y", "n"]:
            CORE_LOG.warning(
                "Report folder already exists. Press [Y/N] to continue or exit..."
            )
            decision = input()
        if decision.lower() == "n":
            CORE_LOG.error(f"{dir} already exist... Remove it or use a different name.")
            raise RuntimeError("Folder already exists")
        else:
            shutil.rmtree(dir)

    os.makedirs(dir)


def parse_timestr(timestr: str):
    if timestr.endswith("hr"):
        return int(timestr[:-2]) * 3600
    elif timestr.endswith("h"):
        return int(timestr[:-1]) * 3600
    elif timestr.endswith("min"):
        return int(timestr[:-3]) * 60
    elif timestr.endswith("m"):
        return int(timestr[:-1]) * 60
    elif timestr.endswith("s"):
        return int(timestr[:-1])

    raise ValueError(
        f"Cannot parse time string: {timestr}. Valid examples: 1hr, 1h, 1min, 1m, 1s"
    )


def is_invalid(output: Dict[str, np.ndarray]):
    for _, o in output.items():
        if np.isnan(o).any() or np.isinf(o).any():
            return True
    return False


_DOT_EXIST = shutil.which("dot") is not None
_CONDA_EXIST = shutil.which("conda") is not None
_APT_EXIST = shutil.which("apt") is not None
_BREW_EXIST = shutil.which("brew") is not None

_CALL_ONCE = False


def _check_dot_install():
    global _CALL_ONCE
    if not _DOT_EXIST and not _CALL_ONCE:
        _CALL_ONCE = True
        VIZ_LOG.warning("`dot` not found.")
        if _CONDA_EXIST or _APT_EXIST or _BREW_EXIST:
            VIZ_LOG.warning("To install via:")
            if _CONDA_EXIST:
                VIZ_LOG.warning(" conda:\t conda install -c anaconda graphviz -y")

            if _APT_EXIST:
                VIZ_LOG.warning(" apt:\t sudo apt install graphviz -y")

            if _BREW_EXIST:
                VIZ_LOG.warning(" brew:\t brew install graphviz")

        VIZ_LOG.warning("Also see: https://graphviz.org/download/")
        return False

    return True


def viz_dot(dotobj, filename: str = None):
    if _check_dot_install():
        if filename is None:
            filename = f"graph.png"

        if isinstance(dotobj, str):
            dotobj = pgv.AGraph(dotobj)

        dotobj.layout("dot")
        dotobj.draw(filename)


def viz_dot_file(dotfile_path: str, output_path: str = None):
    """从文件读取DOT格式并生成图片，避免命令行参数过长问题
    
    Args:
        dotfile_path: DOT文件路径
        output_path: 输出图片路径，默认为DOT文件同目录下同名.png文件
    """
    if not HAS_PYGRAPHVIZ:
        VIZ_LOG.warning("缺少pygraphviz，无法生成可视化图片")
        return
    
    if not _check_dot_install():
        VIZ_LOG.warning("无法找到graphviz的dot命令，跳过图片生成")
        return
    
    if not os.path.exists(dotfile_path):
        VIZ_LOG.error(f"DOT文件不存在: {dotfile_path}")
        return
    
    try:
        # 确定输出路径
        if output_path is None:
            base_name = os.path.splitext(dotfile_path)[0]
            output_path = f"{base_name}.png"
        
        # 读取DOT文件内容
        with open(dotfile_path, 'r') as f:
            dot_content = f.read()
        
        # 使用pygraphviz渲染
        try:
            graph = pgv.AGraph(dot_content)
            graph.layout('dot')  # 使用dot布局算法
            graph.draw(output_path)
            VIZ_LOG.info(f"成功生成图片: {output_path}")
        except Exception as e:
            # 尝试分块处理或通过临时文件处理
            VIZ_LOG.warning(f"使用pygraphviz渲染失败，尝试使用系统命令: {e}")
            # 使用系统命令处理
            import subprocess
            try:
                result = subprocess.run(
                    ['dot', '-Tpng', '-o', output_path, dotfile_path],
                    capture_output=True,
                    text=True,
                    check=False
                )
                if result.returncode != 0:
                    raise RuntimeError(f"dot命令执行失败: {result.stderr}")
                VIZ_LOG.info(f"使用命令行方式成功生成图片: {output_path}")
            except Exception as cmd_err:
                VIZ_LOG.error(f"处理DOT时发生异常: {cmd_err}")
                
    except Exception as e:
        VIZ_LOG.error(f"处理DOT文件时发生错误: {e}")


def op_filter(topset, include=None, exclude=None):
    if include is not None and exclude is not None:
        # use either include or exclude
        raise ValueError("Cannot use both include and exclude")

    if include:
        return [op for op in topset if op.name() in include]

    if exclude:
        return [op for op in topset if op.name() not in exclude]

    return topset


def hijack_patch_requires(patch_paths: Union[PathLike, List[PathLike]]):
    patch_paths = (
        patch_paths if isinstance(patch_paths, (ListConfig, list)) else [patch_paths]
    )
    for f in patch_paths:
        assert os.path.isfile(
            f
        ), "mgen.requires_patch must be a list of file locations."
        text = open(f).read()
        assert (
            "@patch_requires(" in text
        ), f"No patch found in the {f} after checking `@patch_requires(`"
        spec = spec_from_file_location("nnsmith.ext.patch_requires", f)
        spec.loader.exec_module(module_from_spec(spec))
        MGEN_LOG.info(f"import patch_requires from {f}")
