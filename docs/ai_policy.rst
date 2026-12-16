.. _ai_policy:

=====================================
Using AI tools to contribute (policy)
=====================================

You may use AI tools (chatbots, coding assistants such as Claude Code, Copilot,
Cursor or Codex) to help you contribute to Stingray. This page explains the
rules. They exist because Stingray is used to produce scientific results:
every line of code must be understood by a person who can answer for it.

AI agents themselves are instructed by the file ``AGENTS.md`` at the top of the
repository, which contains the same rules written for them. Most coding
assistants read it automatically.

You are the author
==================

- **You take full responsibility for everything you submit**, whoever or
  whatever wrote the first draft. Before opening a pull request, read every
  changed line and make sure you understand what it does and why. Reviewers may
  ask you to explain any part of it; "the AI wrote it" is not an answer.
- **Do not add "Co-authored-by" lines for AI tools** (or "Generated with ..."
  lines) to commit messages. Git records who is responsible for a change, and
  that is you.
- **Do say in the pull request description that you used AI, and for what**,
  in one line. For example: "Tests and first draft of the fix written with
  Claude Code; reviewed and edited by me." This helps reviewers know where to
  look more carefully. It does not make your pull request less welcome.
- Write review replies and issue reports yourself. You can use AI to help with
  the language, but the content must be yours, and short.
- Pull requests that look like unreviewed AI output (large, unfocused,
  untested, or whose author cannot explain them) will be closed.
- Do not use AI tools to look for small bugs in many projects at once and send
  us the results. Such bulk contributions get low priority: see
  :ref:`contribution-priority`.

How to work
===========

These rules apply to every contribution, but they matter most with AI tools,
which can produce a lot of plausible-looking code very quickly.

Plan before coding
------------------

For anything beyond a small fix, open an issue or write to us first and agree
on what to change. Keep each pull request to one task. Do not let the tool
"tidy up" code that your task does not need to touch: unrelated changes make
review much harder.

If you believe a different method is faster or more accurate than the one
already in Stingray, show it: include a benchmark (timings) or a numerical
comparison with the existing code in the pull request.

Write the tests first
---------------------

We use *test-driven development*: you first write a test that describes what
the code should do, then write the code that makes the test pass.

- **For a bug fix**, first write a test that reproduces the bug and check that
  it **fails** on the current ``main`` branch. Then fix the bug and check that
  the test now passes. A bug fix without such a test will usually not be
  merged, because nothing would stop the bug from coming back.
- **For a new feature**, write tests that check its results, preferably against
  a case you can compute by hand or a known result from the literature.
- Give each test a one- or two-sentence docstring saying what it checks.
- Keep tests small and fast. The whole test suite runs on every pull request,
  on several operating systems and Python versions, so slow or redundant tests
  cost everyone time.

Avoid monkeypatching and mocking
--------------------------------

*Monkeypatching* and *mocking* mean replacing a piece of code with a fake one
while a test runs (for example with pytest's ``monkeypatch`` fixture or
``unittest.mock``). AI tools use them often, to force a test to pass. In
Stingray, avoid them: a test that replaces the code it is testing does not
test much. Build real input data that exercises the code instead.

The usual exception is an *optional dependency*, a package that Stingray can use
but does not require (such as ``numba`` or ``h5py``). There it can be
reasonable to check what happens when the package is missing. If you think you
need a mock for any other reason, explain why in the pull request.

Code style
----------

Our style is checked automatically by `ruff <https://docs.astral.sh/ruff/>`__,
run through the ``pre-commit`` tool. Before each commit, run

.. code-block:: bash

    pre-commit run --all-files

and commit any changes it makes (new files must be added with ``git add``
first, or ``pre-commit`` ignores them). The same check runs in CI as
``tox -e codestyle``. Beyond that, see :doc:`the coding guidelines
<contributing>`: in short, follow the style of the code around yours, write a
`numpydoc <https://numpydoc.readthedocs.io/en/latest/format.html>`__ docstring
for every public function and class, declare public names in ``__all__``, and
do not add new required dependencies.

Commits
-------

Make one commit per logical change, each with a short, one-line message saying
what it does (for example "Keep tstart a scalar in Lightcurve.apply_gtis").

Changelog entry
---------------

Each pull request adds a short file to ``docs/changes/`` that becomes part of
the release notes (we use a tool called ``towncrier`` to collect them; see
``docs/changes/README.rst`` for file names and types).

- Write **one sentence**, for users: what changed for them, not how you
  implemented it. For example::

      ``Lightcurve.apply_gtis()`` keeps ``tstart`` a scalar, which previously broke ``join()``.

- Only a pull request with substantial work touching several features may
  have a longer entry, such as a short list.

Documentation
-------------

If your change affects what users see, update the documentation: docstrings,
the pages in ``docs/``, and the tutorial notebooks if relevant.
