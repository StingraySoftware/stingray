===================================
Get Help, Report Bugs or Contribute
===================================

Reporting Bugs and Issues, Getting Help, Providing Feedback
===========================================================

We would love to hear from you!
We are writing Stingray to be useful to you, so if you encounter problems, have questions, would like to request features or just want to chat with us, please don't hesitate to get in touch!

The best and easiest way to get in touch with us regarding bugs and issues is the GitHub `Issues page <https://github.com/StingraySoftware/stingray/issues>`_.
If you're not sure whether what you've encountered is a bug, if you have any questions or need advice getting some of the code to run, or would like to request a feature or suggest additions/changes, you can also contact us via the Slack group or our mailing list.

Please use `this link <https://join.slack.com/t/stingraysoftware/shared_invite/zt-49kv4kba-mD1Y~s~rlrOOmvqM7mZugQ>`_ to join Slack or send `one of us <https://github.com/orgs/StingraySoftware/people>`_ an email to join the mailing list.

Getting Involved with Development
=================================

We encourage you to get involved with Stingray in any way you can!
First, read through the `README <https://github.com/StingraySoftware/stingray/blob/master/README.rst>`_.
Then, fork the `stingray <https://github.com/StingraySoftware/stingray>`_ and `notebooks <https://github.com/StingraySoftware/notebooks>`_ repositories (if you need a primer on GitHub and git version control, `look here <https://www.webpagefx.com/blog/web-design/git-tutorials-beginners/>`_) and work your way through the Jupyter notebook tutorials for the main modules.
Once you've familiarized yourself with the basics of Stingray, go to the `Stingray issues page <https://github.com/StingraySoftware/stingray>`_ and try to tackle one!
Finally, you can read `these slides <https://speakerdeck.com/abigailstev/time-series-exploration-with-stingray>`_ from a talk on Stingray in 2021 at the 9th Microquasar Workshop.

For organizing and coordinating the software development, we have a Slack group and a mailing list -- please use `this link <https://join.slack.com/t/stingraysoftware/shared_invite/zt-49kv4kba-mD1Y~s~rlrOOmvqM7mZugQ>`_ for Slack or send `one of us <https://github.com/orgs/StingraySoftware/people>`_ an email to join.


Contributing to Stingray
========================

   All great things have small beginnings.

Hello there! We love and appreciate every small contribution you can
make to improve Stingray! We are proudly open source and believe
our(yes! yours as well) work will help enhance the quality of research
around the world. We want to make contributing to stingray as easy and
transparent as possible, whether it’s:

-  Reporting a bug
-  Discussing the current state of the code
-  Submitting a fix
-  Proposing new features

A successful project is not just built by amazing programmers but by the
combined, unrelenting efforts of coders, testers, reviewers, and
documentation writers. There are a few guidelines that we need all
contributors to follow so that we can have a chance of keeping on top of
things.

If you use AI tools to write code, also read :doc:`ai_policy`.

.. _contribution-priority:

How we prioritize contributions
-------------------------------

Stingray is maintained by a few researchers in their spare time, so we have
to choose what to look at first.

**If you need Stingray for your research, you are our priority.** Student
projects count. Open as many issues and pull requests as you need. They don't
have to be perfect: if you are new to GitHub or to Python, we will do our best
to help you. Tell us what you are using Stingray for: it helps us a lot.

**Bulk contributions get low priority.** We call them "bulk" when the author
opens many pull requests across unrelated projects, or when the author's
activity is hidden and we cannot tell. A bot gives these issues and pull
requests the ``low-priority`` label. We look at a few of them each week, and we may close
the others without a review.

If your contributions have low priority, please keep only one pull request open
at a time. We will look at the oldest first, and may close the others.

There are three exceptions, which we treat like any other contribution:

- fixes for security problems;
- fixes for wrong numerical results in commonly used functions. Include a
  short script that shows the wrong number on the current ``main`` branch;
- pull requests that solve an issue we marked with the ``accepted`` label.

We can make mistakes. If your contribution got the ``low-priority`` label but
you need Stingray for your research, write a comment describing your project
and the data you are analyzing, and we will reconsider.

Contribution Guidelines
-----------------------

Contributions from everyone, experienced and inexperienced, are welcome!
If you don’t know where to start, look at the `Open
Issues <https://github.com/StingraySoftware/stingray/issues>`__ and/or
get involved in our `Slack
channel <https://join.slack.com/t/stingraysoftware/shared_invite/zt-49kv4kba-mD1Y~s~rlrOOmvqM7mZugQ>`__. This code is
written in Python 3.12+, but in general we will follow the Astropy/ Numpy
minimum Python versions. Tests run at each commit during Pull Requests,
so it is easy to single out points in the code that break this
compatibility.

-  **Branches:**

   -  Don’t use your main **branch (forked) for anything. Consider
      deleting your main** branch.
   -  Make a new branch, called a feature branch, for each separable set
      of changes: “one task, one branch”.
   -  Start that new feature branch from the most current development
      version of stingray.
   -  Name of branch should be the purpose of change eg.
      *bugfix-for-issue20* or *refactor-lightcurve-code.*
   -  Never merge changes from stingray/main into your feature branch.
      If changes in the development version require changes to our code
      you can rebase, but only if asked.

-  **Commits:**

   -  Make frequent commits.
   -  One commit per logical change in the code-base.
   -  Add commit message.

-  **Naming Conventions:**

   -  Change name of the remote origin(*yourusername/stingray*) to your
      *github-username.*
   -  Name the remote that is the primary stingray repository(
      *StingraySoftware/stingray*) as stingray.

Contribution Workflow
~~~~~~~~~~~~~~~~~~~~~

These, conceptually, are the steps you will follow in contributing to
Stingray. These steps keep work well organized, with readable history.
This in turn makes it easier for project maintainers (that might be you)
to see what you’ve done, and why you did it:

1. Regularly fetch latest stingray development version ``stingray/main``
   from GitHub.
2. Make a new feature branch. **Recommended:** Use virtual environments
   to work on branch.
3. Editing Workflow:

   1. One commit per logical change.
   2. Run tests to make sure that changes don’t break existing code.
   3. Code should have appropriate docstring.
   4. Format code appropriately, using ``pre-commit`` as described below.
   5. Update appropriate documentation if necessary and test it on
      sphinx.
   6. Write tests that cover all code changes.
   7. If modifications require more than one commit, break changes into
      smaller commits. Commits involving just the docs might use ``[docs only]`` in
      their commit message to avoid running all the tests. *Very* trivial commits
      (e.g. a space in a docstring) might skip *all* tests with ``[skip ci]`` in
      their commit message.
   8. Write a changelog entry in ``towncrier`` format (see below)
   9. Push the code on your remote(forked) repository.

4. All code changes should be submitted via PRs (i.e. fork, branch, work
   on stuff, just submit pull request). Code Reviews are super-useful:
   another contributor can review the code, which means both the
   contributor and reviewer will be up to date with how everything fits
   together, and can get better by reading each other’s code! :)
5. Take feedback and make changes/revise the PR as asked.

Coding Guidelines
-----------------

Compatibility and Dependencies
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

-  **Compatibility:** All code must be compatible with **Python 3.12**
   **or later**, and with the **latest two major releases of Astropy**.
-  **Dependency Management:**

   -  The core package and affiliated packages should be importable with
      no dependencies other than the `Python Standard
      Library <https://docs.python.org/3/library/index.html>`__,
      `astropy <https://docs.astropy.org/en/stable/>`__>=4.0,
      `numpy <https://numpy.org/doc/stable/>`__>=1.17.0,
      `scipy <https://docs.scipy.org/doc/scipy/>`__>=1.1,
      `matplotlib <https://matplotlib.org/contents.html>`__>=3.0
   -  Additional dependencies are allowed for sub-modules or in function
      calls, but they must be noted in the package documentation and
      should only affect the relevant component. In functions and
      methods, the optional dependency should use a normal ``import``
      statement, which will raise an ``ImportError`` if the dependency
      is not available.
   -  **Import speed:** ``import stingray`` should stay fast. Packages
      that take long to load and that only some functions need
      (e.g. ``matplotlib``, ``scipy.stats``, ``scipy.signal``,
      ``scipy.optimize``, ``astropy.table``, ``h5py``) are imported
      inside the functions that use them, not at the top of the module.
      ``import stingray.pulse`` must not load Matplotlib, these parts of
      SciPy, or PINT: PINT is loaded only when some code uses it, or asks
      for ``HAS_PINT``, ``get_model`` or ``toa``.
      ``stingray/tests/test_import.py`` checks this.
   -  **Public names:** every module lists its public functions and
      classes in ``__all__``; only those are documented. Only the main
      classes (``EventList``, ``Lightcurve``, the spectra, ...) are
      available directly as ``stingray.<name>``: they are imported one by
      one in ``stingray/__init__.py``. Functions are imported from their
      modules, e.g. ``from stingray.fourier import avg_pds_from_timeseries``.
      ``stingray/tests/test_import.py``
      checks that every module has an ``__all__`` and that every name in
      it exists.

Coding Style and Conventions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

-  **Style Guide:**

   -  Follow the `PEP8 style
      guide <https://www.python.org/dev/peps/pep-0008/>`__. Follow the
      existing coding style within the sub-package and avoid changes
      that are purely stylistic.
   -  Indentation should be **ONLY** with **four spaces** no mixing of
      tabs-and-spaces.
   -  Maximum line length should be **100** characters unless doing so
      makes the code unreadable, ugly.
   -  Functions and methods should be lower-case only, and separated by
      a ``_`` in case of multiple words eg. ``my_new_method``.
   -  Use verbose variable names (readability > economy). Only loop
      iteration variables are allowed to be a single letter.
   -  Classes start with an upper-case letter and use CamelCase eg.
      ``MyNewClass``.
   -  Inline comments should start with two spaces and a single #.

- **Formatting Style:** The new Python 3 formatting style should be
  used, i.e., f-strings ``f"{variable_name}"`` or
  ``"{0}".format(variable_name}`` should be used instead of
  ``"%s" % (variable_name)``.

- **Linter and Code Formatter:** Code style and formatting are checked
  with `ruff <https://docs.astral.sh/ruff/>`__, run through the
  **pre-commit** tool. The same check runs in CI as ``tox -e codestyle``.

- To set up pre-commit locally for the Stingray project, follow these steps:

  1. Install the pre-commit package:

     .. code-block:: bash

        $ pip install pre-commit

  2. Run pre-commit on all files in the Stingray repository:

     .. code-block:: bash

        $ pre-commit run --all-files

     Do this before each commit. The tools may automatically modify some files, while in other cases, they will report issues that require manual correction. If pre-commit makes changes to any files, those changes will appear as new modifications, which need to be staged before committing. New files must be added with ``git add`` first, or pre-commit ignores them.

-  **Imports:**

   -  Absolute imports are to be used in general. The exception to this
      is relative imports of the form ``from . import modulename``, this
      convention makes it clearer what code is from the current
      sub-module as opposed to from another. It is best to use when
      referring to files within the same sub-module.
   -  The import ``numpy as np``, ``import scipy as sp``,
      ``import matplotlib as mpl``, and
      ``import matplotlib.pyplot as plt`` naming conventions should be
      used wherever relevant. ``from packagename import *`` should never
      be used, except as a tool to flatten the namespace of a module.

-  **Variable access in Classes:**

   -  Classes should either use direct variable access, or Python’s
      property mechanism for setting object instance variables.
      ``get_value/set_value`` style methods should be used only when
      getting and setting the values requires a
      computationally-expensive operation.
   -  Attribute names should be descriptive if possible, use names of
      desserts otherwise (e.g. for dummy test classes)

-  **super() function:** Classes should use the built-in ``super()``
   function when making calls to methods in their super-class(es) unless
   there are specific reasons not to. ``super()`` should be used
   consistently in all sub-classes since it does not work otherwise.

-  **Multiple Inheritance:** Multiple inheritance should be avoided in
   general without good reason.

-  **init.py:** The ``__init__.py`` files for modules should not contain
   any significant implementation code. ``__init__.py`` can contain
   docstrings and code for organizing the module layout, however if a
   module is small enough that it fits in one file, it should simply be
   a single file, rather than a directory with an ``__init__.py`` file.

Standard output, warnings, and errors
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

-  **Print Statement:** Used only for outputs in methods and scenarios
   explicitly requested by the user
-  **Errors and Exceptions:** Always use the ``raise`` with built-in or
   custom exception classes. The nondescript ``Exception`` class should
   be avoided as much as possible, in favor of more specific exceptions
   (*IOError, ValueError* etc.).
-  **Warnings:** Always use the
   ``warnings.warn(message, warning_class)``\ for warnings. These get
   redirected to ``log.warning()`` by default, but one can still use the
   standard warning-catching mechanism and custom warning classes.
-  **Debugging and Informational messages:** Always use
   ``log.info(message)`` and ``log.debug(message)``. The logging system
   uses the built-in Python logging module.

Data and Configuration
~~~~~~~~~~~~~~~~~~~~~~

-  **Storing Data:**

   -  Packages can include data in a directory named *data* inside a
      subpackage source directory as long as it is less than about 100
      kB.
   -  If the data exceeds this size, it should be hosted outside the
      source code repository, either at a third-party location on the
      internet.

Documentation and Testing
~~~~~~~~~~~~~~~~~~~~~~~~~

-  **Docstrings:**

   -  Docstrings must be provided for all public classes, methods, and
      functions.
   -  Docstrings should follow the `numpydoc
      style <https://numpydoc.readthedocs.io/en/latest/format.html>`__
      and reStructured Text format.
   -  Write usage examples in the docstrings of all classes and
      functions whenever possible. These examples should be short and
      simple to reproduce. Users should be able to copy them verbatim
      and run them.

-  **Unit tests:** Provided for as many public methods and functions as
   possible, and should adhere to the standards set in the Testing
   Guidelines.
-  **Building Documentation:**

   -  Use sphinx to build the documentation.
   -  All extra documentation should go into a /docs sub-directory under
      the main stingray directory.

Updating and Maintaining the Changelog
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Stingray uses ```towncrier`` <https://pypi.org/project/towncrier/>`__
which is used to generate the ``CHANGELOG.rst`` file at the root of the
package.

As described in ``docs/changes/README.rst``, the changelog fragment
files should be added to each pull request. The changelog will be read
by users, so this description should be aimed at stingray users instead
of describing internal changes which are only relevant to the
developers. The idea is that the changelog lists all new features, API
changes, bugfixes, and so on that have been added to stingray between
versions so that a user can easily follow the changes without having to
go through the entire git log.

The towncrier tool will automatically reflow your text. You can install
towncrier and then run ``towncrier --draft`` if you want to get a
preview of how your change will look in the final release notes.

Making a Release
~~~~~~~~~~~~~~~~

Releases reach PyPI automatically. A maintainer creates a release on GitHub
with a new tag (e.g. ``v3.0.0``). The ``release.yml`` workflow
then builds the package, takes its version from the tag, and uploads it to PyPI
through `trusted publishing <https://docs.pypi.org/trusted-publishers/>`__:
the workflow authenticates without a stored PyPI password or API token.
Revoke any old publishing tokens separately. Do not upload releases by hand.

Nobody needs to run ``towncrier`` by hand. After the upload, the workflow
opens a pull request named "Changelog for <tag> (main)", which adds the
compiled changelog to ``CHANGELOG.rst`` and deletes the fragments it used.
Merge it promptly: until then, those fragments are still on ``main``. GitHub
does not run the tests on pull requests opened by a workflow, so if a required
check stays pending, close and reopen the pull request to start it.

A release made from a maintenance branch (e.g. ``v2.4.x``) gets a second pull
request, against that branch. Each pull request removes only the fragments
that were part of the release, so a fix backported to ``v2.4.x`` with the same
fragment file is listed under the 2.4 release on both branches and does not
appear again in the next release from ``main``. Pre-releases
(e.g. ``v3.0.0rc1``) get the compiled changelog in their package but open no
pull request, so the final release still finds its fragments.

Backporting a Fix
~~~~~~~~~~~~~~~~~

A fix merged into ``main`` can also go into a patch release of the previous
version, made from a maintenance branch such as ``v2.4.x``. Copying it there is
called a backport. To ask for one, a maintainer adds the label
``backport v2.4.x`` to the pull request, before or after merging it. Once the
pull request is merged, the ``backport.yml`` workflow copies its commits to
``v2.4.x`` and opens a pull request named "[Backport v2.4.x] <original title>".
GitHub does not run the tests on pull requests opened by a workflow, so close
and reopen it to start them, then merge it as usual. It carries the same
changelog fragment as the original, so the fix is listed only once.

If the commits do not apply cleanly to the maintenance branch, the workflow
opens nothing and comments on the original pull request with the git commands
to do the backport by hand. To backport to a new maintenance branch, create a
label named ``backport <branch name>``.

Testing Guidelines
------------------

The testing framework used by stingray is the ``pytest`` framework with ``tox``.
To run the tests, you will need to make sure you have the pytest package
(version 3.1 or later) as well as the tox tool installed.

-  Execute tests using the ``tox -e <test environment>`` command.
-  All tests should be py.test compliant: http://pytest.org/latest/.
-  Keep all tests in a /tests subdirectory under the main stingray
   directory.
-  Write one test script per module in the package.
-  Extra examples can go into an /examples folder in the main stingray
   directory, scripts that gather various data analysis tasks into
   longer procedures into a /scripts folder in the same location.

Test Coverage
~~~~~~~~~~~~~

Test coverage is measured by the test environments whose name ends in ``-cov``
(for example ``py312-test-alldeps-cov``) and is reported to
`Codecov <https://codecov.io/gh/StingraySoftware/stingray>`__.

Sending a report to Codecov needs a repository upload token, and GitHub does not
make repository secrets available to workflow runs started by a pull request
opened from a fork. For that reason the reports are not sent from the ``CI
Tests`` workflow. Each coverage job stores its ``coverage.xml`` as a build
artifact instead, and a second workflow, ``codecov_upload.yml``, is triggered
once ``CI Tests`` has finished. That workflow runs in the context of the main
repository rather than the fork, so it has the token, and it sends every report
of the run to Codecov in a single upload.

As a contributor there is nothing to do differently: your coverage will be
reported on your pull request a little after the tests themselves have
finished, by a separate ``Upload coverage to Codecov`` workflow run. Because
GitHub only runs the version of a ``workflow_run`` workflow that is on the
default branch, changes to ``codecov_upload.yml`` itself only take effect once
they are merged into ``main``.

Community Guidelines
--------------------

Our Pledge
~~~~~~~~~~

In the interest of fostering an open and welcoming environment, we as
contributors and maintainers pledge to making participation in our
project and our community a harassment-free experience for everyone,
regardless of age, body size, disability, ethnicity, gender identity and
expression, level of experience, nationality, personal appearance, race,
religion, or sexual identity and orientation.

Our Standards
~~~~~~~~~~~~~

Examples of behavior that contributes to creating a positive environment
include:

-  Using welcoming and inclusive language
-  Being respectful of differing viewpoints and experiences
-  Gracefully accepting constructive criticism
-  Focusing on what is best for the community
-  Showing empathy towards other community members

Examples of unacceptable behavior by participants include:

-  The use of sexualized language or imagery and unwelcome sexual
   attention or advances
-  Trolling, insulting/derogatory comments, and personal or political
   attacks
-  Public or private harassment
-  Publishing others’ private information, such as a physical or
   electronic address, without explicit permission
-  Other conduct which could reasonably be considered inappropriate in a
   professional setting

Our Responsibilities
~~~~~~~~~~~~~~~~~~~~

Project maintainers are responsible for clarifying the standards of
acceptable behavior and are expected to take appropriate and fair
corrective action in response to any instances of unacceptable behavior.

Project maintainers have the right and responsibility to remove, edit,
or reject comments, commits, code, wiki edits, issues, and other
contributions that are not aligned to this Code of Conduct, or to ban
temporarily or permanently any contributor for other behaviors that they
deem inappropriate, threatening, offensive, or harmful.

Scope
~~~~~

This Code of Conduct applies both within project spaces and in public
spaces when an individual is representing the project or its community.
Examples of representing a project or community include using an
official project e-mail address, posting via an official social media
account, or acting as an appointed representative at an online or
offline event. Representation of a project may be further defined and
clarified by project maintainers.

Enforcement
~~~~~~~~~~~

Instances of abusive, harassing, or otherwise unacceptable behavior may
be reported by contacting the project team at any of our personal email
addresses or through private Slack communication. The project team will
review and investigate all complaints, and will respond in a way that it
deems appropriate to the circumstances. The project team is obligated to
maintain confidentiality with regard to the reporter of an incident.
Further details of specific enforcement policies may be posted
separately.

Project maintainers who do not follow or enforce the Code of Conduct in
good faith may face temporary or permanent repercussions as determined
by other members of the project’s leadership.

Attribution
~~~~~~~~~~~

This Code of Conduct is adapted from the `Contributor
Covenant <https://contributor-covenant.org>`__, version 1.4, available at
`https://contributor-covenant.org/version/1/4 <https://contributor-covenant.org/version/1/4/>`__
