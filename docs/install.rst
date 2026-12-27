Installation
************

There are three ways to install Stingray: with ``pip``, with ``conda``, or from the source code.

With ``pip``
============

To install Stingray with only the packages that it cannot work without::

    $ pip install stingray

We also recommend installing the packages that make it faster, and that let it read and write more
types of files::

    $ pip install "stingray[recommended]"

To have all features (but see below for Gaussian Processes)::

    $ pip install "stingray[all]"

With ``conda``
==============

If you manage your Python packages with ``conda`` or ``mamba``, install Stingray from the
``conda-forge`` channel::

    $ conda install -c conda-forge stingray

From the source code
====================

To use the development version, with the latest features (and the latest bugs!), clone
`our repository <https://github.com/StingraySoftware/stingray>`_ and install Stingray from there::

    $ git clone --recursive https://github.com/StingraySoftware/stingray.git
    $ cd stingray
    $ pip install -e "."

If you want to contribute to Stingray, follow the instructions in :doc:`development` instead.

.. _dependencies:

Packages used by Stingray
=========================

Stingray always needs these packages, that are installed automatically:

+ python>=3.12
+ astropy>=6.1
+ numpy>=2.0
+ scipy>=1.13
+ matplotlib>=3.8.4

These are the **recommended** ones, installed by ``stingray[recommended]``:

+ numba (**highly** recommended: it makes many calculations much faster)
+ pyfftw (for the fastest FFT in the West)
+ finufft (for the Fourier transform of unbinned events, see :doc:`ft_method`)
+ h5py and pyyaml (for input/output)
+ statsmodels (for some statistical analysis)

Others are only needed for some features. ``stingray[all]`` installs them, together with the
recommended ones:

+ emcee and corner (to fit power spectra with Markov chains, and plot the results)
+ pint-pulsar and jplephem (for pulsar timing)
+ `UltraNest <https://johannesbuchner.github.io/UltraNest/index.html>`_ (for the Bayesian excess variance, ``stingray.bexvar``)
+ lightkurve, pandas and xarray (to convert Stingray objects to and from those packages)
+ fsspec, numcodecs and pyarrow (for input/output)

If you also install ``tqdm``, long calculations show a progress bar.

Gaussian Processes
------------------

For the Gaussian Process modeling in ``stingray.modeling.gpmodeling``, you will need
jax, tinygp, jaxns (version 2.6 or later, but not 3) and tfp-nightly. Install them with::

    $ pip install "stingray[gp]"

These are not part of ``stingray[all]``: jaxns requires ``tfp-nightly``, a daily development
build of TensorFlow Probability, because the stable release does not work with current jax.

If you have an Nvidia graphics card, follow the installation instructions of jax and
tensorflow-probability to make use of it: the calculations will be much faster.

.. _testsuite:

Testing your installation
=========================

It is a good idea to run the tests before you use Stingray. Install the packages needed by the tests
with::

    $ pip install "stingray[test]"

and then run them with::

    $ pytest --pyargs stingray

If some tests fail, please tell us on the `Issues page
<https://github.com/StingraySoftware/stingray/issues>`_.

Notes for Windows
=================

Before version 2.0, ``numpy`` on Windows represented ``int`` numbers with 32 bits, and the sum of a light
curve made of integers could be wrong. For this reason, on Windows Stingray gives a warning and converts
the ``counts`` of light curves to floating-point numbers. The rounding errors that this creates are
negligible.
