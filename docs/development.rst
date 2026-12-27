Setting up for development
**************************

This page explains how to install Stingray to work on its code or its documentation, how to run the
tests, and how to build the documentation. For everything else (what to work on, code style, pull
requests), see :doc:`contributing`.

Installing the development version
==================================

First, fork `our repository <https://github.com/StingraySoftware/stingray>`_ on GitHub, and clone the
fork::

    $ git clone --recursive https://github.com/<your github username>/stingray.git

The ``--recursive`` option also downloads the tutorials, that are in a `separate repository
<https://github.com/StingraySoftware/notebooks>`_.

Then, add a link to the main repository, that you will need to stay up to date with it::

    $ cd stingray
    $ git remote add upstream https://github.com/StingraySoftware/stingray.git

Finally, install Stingray with everything that is needed for the tests and the documentation. With the
``-e`` option, the changes that you make to the code have effect without installing it again::

    $ pip install -e ".[all,test,docs]"
    $ pip install tox pre-commit

Running the tests
=================

Stingray uses `pytest <https://pytest.org>`_ and `tox <https://tox.readthedocs.io>`_ for testing. ``tox``
creates a clean environment, installs Stingray there, and runs all the tests::

    $ tox -e test

While you work, it is faster to run a single test file in your own environment, for example::

    $ pytest stingray/tests/test_io.py

.. _building-docs:

Building the documentation
==========================

The documentation is hosted `here <https://docs.stingray.science/>`_. It is built with `sphinx
<https://www.sphinx-doc.org/en/stable/>`_ and the extensions `sphinx-astropy
<https://pypi.org/project/sphinx-astropy/>`_ and `nbsphinx <https://pypi.org/project/nbsphinx/>`_,
that transforms the notebooks into web pages.

Building the notebook tutorials also requires the standalone
`Pandoc executable <https://pandoc.org/installing.html>`_. The ``docs`` extra
installs the ``pandoc`` Python wrapper. If you use Conda, install the executable
in the environment you use to build the docs.

.. code-block:: console

    $ conda install -c conda-forge pandoc

If you encounter ``nbsphinx.NotebookError: PandocMissing``, check that the
directory containing the Pandoc executable is on your ``PATH``. Run
``pandoc --version`` in the same terminal you use to build the docs.

The quickest way to build the documentation is with ``tox``, from the main ``stingray`` folder::

    $ tox -e build_docs

Alternatively, use the ``Makefile`` in the ``docs`` folder::

    $ cd docs
    $ make html

In both cases, open ``docs/_build/html/index.html`` in your browser to see the result.

How the documentation is organized
==================================

The front page (``docs/index.rst``) lists all the pages, in five groups:

* **Getting started**: installation, a first analysis, and what changed in the last version.
* **Tutorials**: how to do things. Each page covers a type of data or analysis: it has a short
  introduction and a list of notebooks, without repeating what is in the notebooks.
* **Methods explained**: why the numbers are what they are. These pages contain the formulas, the
  references, and the tests that show how well a method works.
* **Reference**: the description of all classes and functions, created from their docstrings, and the
  changelog.
* **The project**: how to contribute and how to cite Stingray.

When you add a page, put it in one of these lists. When you add a notebook, put it in the list of
the right tutorial page. The title of the page and the entries in the menus come from the headings of
the notebook: the `README of the notebooks repository
<https://github.com/StingraySoftware/notebooks#writing-a-tutorial>`_ explains how to write them.

Tutorials and methods should link to each other. For example, the tutorials about cross spectra show how
to calculate the coherence, and :doc:`coherence` explains how its error bars are estimated.

Animations
==========

Some pages contain an animation that explains the basics of a method. Each one is a JavaScript file in
``docs/_static/animations``, that runs in the browser of the reader and does not need any external
library. All of them share the style in ``animations.css`` and the drawing functions in ``common.js``. To
add one, start from the ``raw:: html`` block and the JavaScript file of :doc:`core` or :doc:`pulsar`, and
follow these rules:

* the animation *calculates* what it shows, with the same definitions as Stingray. Keep the calculations at
  the top of the file, in functions that also work without a browser, and compare their results with those
  of Stingray. For example, the powers of ``fourier_transform.js`` were compared with
  ``Powerspectrum(lc, norm="leahy")`` (the differences are only due to rounding), and the profiles of
  ``pulsar.js`` with ``fold_events`` (they are identical);
* nothing moves until the reader presses a button, and there is always a way to stop;
* the text of the page explains the method also to those who cannot see the animation. Readers without
  JavaScript see a still image: a screenshot, with the same name as the script.

Add each new animation to the list in :doc:`basics`, and link it from the one before. Put the animations in
the ``.rst`` pages, not in the notebooks: GitHub and Jupyter often block scripts in notebooks.
