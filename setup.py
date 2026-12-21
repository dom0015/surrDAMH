"""Installation of SurrDAMH: ``pip install -e .`` from this directory (see README.md)."""
from pathlib import Path

from setuptools import find_packages, setup

setup(
    name="surrDAMH",
    version="2.0.0",
    description="Surrogate-accelerated delayed-acceptance Metropolis-Hastings sampling for Bayesian inversion",
    long_description=Path(__file__).with_name("README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    author="Simona Bérešová",
    author_email="simona.beresova@ugn.cas.cz",
    url="https://github.com/dom0015/surrDAMH",
    license="GPL-3.0-or-later",
    classifiers=[
        "License :: OSI Approved :: GNU General Public License v3 or later (GPLv3+)",
        "Programming Language :: Python :: 3",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Mathematics",
    ],
    keywords=["Bayesian inversion", "Markov chain Monte Carlo", "delayed acceptance", "Metropolis-Hastings",
              "surrogate model"],
    packages=find_packages(include=["surrDAMH", "surrDAMH.*"]),
    python_requires=">=3.10",
    install_requires=["numpy>=1.13.4", "scipy", "pandas", "matplotlib", "mpi4py", "scikit-learn", "torch", "emcee"],
)
