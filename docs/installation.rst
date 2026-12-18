Getting Started
===============

Installation
------------

You can install **openadmet-models** via our GitHub package. If you want the latest development version, clone the repository and install in editable mode:

.. code-block:: bash

    git clone git@github.com:OpenADMET/openadmet-models.git
    cd openadmet-models

Four install routes are supported:

.. list-table::
   :header-rows: 1

   * - Route
     - Status
     - Platforms
     - Python
     - Lock file
   * - `pixi <https://pixi.sh>`_
     - Recommended; tested in CI
     - Linux x86_64, macOS Apple silicon
     - 3.12, 3.13
     - ``pixi.lock``
   * - `uv <https://docs.astral.sh/uv/>`_
     - Supported; tested in CI
     - Linux x86_64
     - 3.12, 3.13
     - ``uv.lock``
   * - pip
     - Tested in CI
     - Linux x86_64
     - 3.12, 3.13
     - none
   * - conda
     - Tested in CI
     - Linux x86_64, macOS Apple silicon
     - 3.12, 3.13
     - none

Pixi installs everything from conda-forge (with PyPI for the few packages that conda-forge does not provide). uv installs from
PyPI and is the fastest route on Linux. On macOS, use pixi or conda (for uv and pip on macOS, see `Known issues`_).

Hardware
--------

The pixi and uv routes offer two hardware targets, which differ in their torch build. pip installs the PyPI build of torch, and the
conda files select the CPU or GPU build by file:

.. list-table::
   :header-rows: 1

   * - Hardware
     - Platform
     - Torch build
   * - CPU
     - Linux x86_64, macOS Apple silicon
     - CPU build on Linux; with pixi on Apple silicon, the standard macOS build, which includes the Metal Performance Shaders (MPS) backend and uses it automatically
   * - CUDA
     - Linux x86_64 with an NVIDIA driver that supports CUDA 12
     - CUDA 12 build (CUDA 12.6 wheels with uv)

To choose, run ``nvidia-smi``. If it prints a ``CUDA Version`` of 12.0 or newer, use the CUDA target. Otherwise, or if the
command is not found, use the CPU target.

ROCm (AMD) is not tested by CI, but we have a `guide to set this up
<https://openadmet.ghost.io/running-the-openadmet-stack-on-amd-gpus-with-rocm/>`__.

Installing
----------

Choose a route. The commands for each hardware target are in the tab.

.. tab-set::

   .. tab-item:: pixi (recommended)

      Install pixi first (see the `pixi documentation <https://pixi.sh>`__), then install an environment:

      .. code-block:: bash

          pixi install
          pixi run openadmet --help

      ``pixi install`` creates the ``default`` environment (``cpu-py312``), which includes the test tools. The package is installed in
      editable mode, so source changes apply immediately. Other environments are identified as ``<hardware>-py<version>``, with hardware
      ``cpu`` or ``cuda`` and Python version ``py312`` or ``py313``. Pass the identifier with ``-e`` to any pixi command:

      .. code-block:: bash

          pixi install -e cpu-py313
          pixi run -e cpu-py313 test-unit
          pixi shell -e cuda-py312

      On Apple silicon, use the ``cpu`` environments: they install the macOS build of torch, which includes MPS. The ``cuda`` environments target the ``linux-64-cuda-12`` platform, which declares a CUDA 12 virtual
      package. Export ``CONDA_OVERRIDE_CUDA=12`` to install one on a machine without a GPU, as the Dockerfile does.

      Packages come from conda-forge unless it does not provide them. The pinned git dependencies (molfeat, neural-pairwise-regression,
      TabPFN, monroe, useful_rdkit_utils) and their dependencies come from PyPI.

   .. tab-item:: uv

      Install uv first (see the `uv documentation <https://docs.astral.sh/uv/>`__). uv downloads the Python interpreter when none
      is installed. Pick the command for your hardware. Each one installs the package in
      editable mode with the test tools:

      .. code-block:: bash

          # Linux, CPU only
          uv sync --extra test --extra cpu

          # Linux, NVIDIA GPU (CUDA 12.6 wheels)
          uv sync --extra test --extra cuda

      Always pass ``--extra cpu`` or ``--extra cuda`` (see `Hardware`_ to choose). Without one, uv installs the PyPI build of
      torch, which on Linux is the CUDA 13 build: about 3.4 GB, and it needs a newer NVIDIA driver than the CUDA 12.6 wheels.
      Add ``--python 3.13`` to use Python 3.13.

      Run commands inside the environment with ``uv run --no-sync``, or activate it with ``source .venv/bin/activate``.
      A plain ``uv run`` syncs again using only the flags passed to it, and that replaces the torch build you selected.

      .. code-block:: bash

          uv run --no-sync openadmet --help

   .. tab-item:: pip

      Create a virtual environment and install from ``pyproject.toml``. This route does not use a lock file, so the
      resolved versions can differ from the tested ones:

      .. code-block:: bash

          python -m venv .venv
          source .venv/bin/activate
          pip install -e ".[test]"          # Python 3.13: add --ignore-requires-python (see Known issues)

      pip installs torch from PyPI, which on Linux is the CUDA 13 build (about 3.4 GB). To choose the build (see `Hardware`_),
      install torch from the PyTorch index first. pip then keeps it when it installs the package:

      .. code-block:: bash

          pip install torch --index-url https://download.pytorch.org/whl/cpu      # CPU
          pip install torch --index-url https://download.pytorch.org/whl/cu126    # NVIDIA GPU
          pip install -e ".[test]"

   .. tab-item:: conda

      The conda files are unlocked and are tested on Python 3.12 and 3.13 (the GPU file has not been solved on macOS). On Python 3.13,
      set ``PIP_IGNORE_REQUIRES_PYTHON=1`` for the first command (see `Known issues`_):

      .. code-block:: bash

          mamba env create -f devtools/conda-envs/openadmet-models.yaml
          mamba activate openadmet-models
          pip install -e . --no-deps

      ``devtools/conda-envs/openadmet-models-gpu.yaml`` is the variant for NVIDIA GPUs (see `Hardware`_ to choose). To solve it on a machine without a GPU,
      export ``CONDA_OVERRIDE_CUDA=12`` first, as for the pixi ``cuda`` environments.

Known issues
------------

**uv and pip on macOS: not supported.** The macOS wheels of torch and scikit-learn bundle an OpenMP runtime (``libomp``), while
the LightGBM and XGBoost wheels search for a Homebrew one. A process that loads several runtimes crashes or stalls inside LightGBM
and XGBoost. Pixi and conda install one shared runtime, so use one of them on macOS. Support for uv and pip on macOS is tracked in
`#625 <https://github.com/OpenADMET/openadmet-models/issues/625>`_.

**uv and pip on Linux: LightGBM does not import.** The LightGBM wheel uses the system OpenMP library. If importing LightGBM fails
with an error about ``libgomp.so.1``, install it: ``sudo apt install libgomp1`` on Debian and Ubuntu. Pixi and conda install it
for you.

**uv and pip on Linux: RDKit does not import.** The RDKit wheel uses system X11 rendering libraries. If importing RDKit fails
with an error about ``libXrender.so.1`` or ``libXext.so.6`` on a headless Linux machine, install them with
``sudo apt install libxrender1 libxext6`` on Debian and Ubuntu. Pixi and conda install them for you.

**pip and conda on Python 3.13: molfeat.** The molfeat fork declares ``requires-python "<=3.13"``, which pip rejects on every
3.13.x release. With pip, add ``--ignore-requires-python`` to the ``pip install -e ".[test]"`` command. With the conda files, set
the variable for the create command:
``PIP_IGNORE_REQUIRES_PYTHON=1 mamba env create -f devtools/conda-envs/openadmet-models.yaml``. uv and pixi are not affected.

Changing dependencies
---------------------

Add a dependency to ``[project.dependencies]`` in ``pyproject.toml``, then update the files for each route below. Commit both lock
files with ``pyproject.toml``. CI installs with ``--locked``, so a stale lock file fails the build.

* uv: run ``uv lock`` (``uv lock --check`` verifies that the lock file agrees with ``pyproject.toml``).
* pixi: if conda-forge provides the package, add it with the same version bounds to the matching
  ``[tool.pixi.dependencies]`` table; otherwise pixi installs it from PyPI. Then run
  ``pixi lock``. For git dependencies, ``pixi lock`` installs the conda part of one environment under ``.pixi/`` to build package
  metadata.
* pip: run ``pip install <package>`` in your environment. The ``pyproject.toml`` entry records it for everyone else.
* conda: add the package to both files in ``devtools/conda-envs/``, under ``pip:`` if conda-forge does not provide it, then run
  ``mamba install <package>`` in your environment.

For a test tool, use the ``test`` lists instead: ``[project.optional-dependencies]`` for uv and pip, and
``[tool.pixi.feature.test.dependencies]`` for pixi.

Container image
---------------

``devtools/containers/Dockerfile`` installs ``cuda-py312`` from ``pixi.lock``. Choose another environment with
``--build-arg PIXI_ENV=<name>``.

For more details, see the full documentation or the README.
