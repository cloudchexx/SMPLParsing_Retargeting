"""setup.py
用于编译 Cython 模块的 setup 文件
"""

from setuptools import setup
from Cython.Build import cythonize
import numpy as np

setup(
    name="retargeter_utils_cython",
    ext_modules=cythonize(
        "retargeter_utils_cython.pyx",
        compiler_directives={
            'language_level': 3,
            'boundscheck': False,
            'wraparound': False,
            'cdivision': True,
        }
    ),
    include_dirs=[np.get_include()]
)
