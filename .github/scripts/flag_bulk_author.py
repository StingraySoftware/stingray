"""Give low priority to issues and pull requests from bulk contributors.

The rule is described in "How we prioritize contributions" in CONTRIBUTING.md.
This script applies it to one issue or pull request, with no AI involved: it
counts the author's recent pull requests in projects that are not their own.
It is run by ``.github/workflows/prioritize.yml``, which explains the settings.

This file and the logs of the workflow are public. The limits are not, so never
write them here, and never print the author's counts.
"""

import datetime
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

LABEL = "low-priority"
ACCEPTED_LABEL = "accepted"
TEAM = {"OWNER", "MEMBER", "COLLABORATOR"}

COMMENT = """\
Thank you for writing. This got the `low-priority` label automatically, because \
its author opens many pull requests across unrelated projects, or because we \
cannot see their activity on GitHub. We look at a few of these each week, so it \
may take a while, and we may close it without a review.

The label can be wrong. If you need Stingray for your research, please reply \
describing your project and the data you are analyzing, and we will reconsider. \
Please also reply if this is one of the exceptions listed in \
[how we prioritize contributions]\
(https://github.com/StingraySoftware/stingray/blob/main/CONTRIBUTING.md#how-we-prioritize-contributions).
"""


class GitHubError(Exception):
    """GitHub did not give a usable answer."""

    def __init__(self, status, text=""):
        super().__init__(f"GitHub answered with status {status}")
        self.status = status
        self.text = text


class GitHub:
    """The few requests to GitHub that the bot needs."""

    def __init__(self, api_url, repo, token, wait=30):
        self.api_url = api_url
        self.repo = repo
        self.token = token
        self.wait = wait

    def request(self, path, data=None):
        """Send one request. Reading is tried three times, writing only once."""
        request = urllib.request.Request(
            self.api_url + path,
            data=None if data is None else json.dumps(data).encode(),
            headers={
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/vnd.github+json",
                "User-Agent": "stingray-prioritize",
            },
        )
        attempts = 3 if data is None else 1
        for attempt in range(1, attempts + 1):
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    return json.load(response)
            except urllib.error.HTTPError as error:
                with error:
                    failure = GitHubError(error.code, error.read().decode(errors="replace"))
                # 403 and 429 also mean "too many requests, try later"
                if error.code not in (403, 429) and error.code < 500:
                    break
            except (urllib.error.URLError, TimeoutError):
                failure = GitHubError("none (no connection)")
            if attempt < attempts:
                time.sleep(self.wait)
        raise failure

    def issue(self, number):
        """Get an issue or a pull request: GitHub treats both as issues here."""
        return self.request(f"/repos/{self.repo}/issues/{number}")

    def recent_activity(self, login, days):
        """Count the recent pull requests of an author outside their own projects.

        Returns the number of pull requests and of projects, or None if GitHub
        does not let us search this author. Any other problem is an error, so
        that nobody is flagged because GitHub was having a bad day.
        """
        since = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days)
        query = f"author:{login} type:pr -user:{login} created:>={since:%Y-%m-%dT%H:%M:%SZ}"
        repos = set()
        for page in range(1, 11):  # GitHub gives at most 10 pages of 100 results
            params = urllib.parse.urlencode({"q": query, "per_page": 100, "page": page})
            try:
                result = self.request(f"/search/issues?{params}")
            except GitHubError as error:
                if error.status == 422 and "cannot be searched" in error.text:
                    return None
                raise
            if result["incomplete_results"]:
                raise GitHubError("200, but an incomplete search")
            repos.update(item["repository_url"] for item in result["items"])
            if page * 100 >= result["total_count"]:
                break
        return result["total_count"], len(repos)

    def flag(self, number):
        """Add the label and the comment."""
        path = f"/repos/{self.repo}/issues/{number}"
        self.request(f"{path}/labels", {"labels": [LABEL]})
        self.request(f"{path}/comments", {"body": COMMENT})


def label_names(issue):
    return {label["name"] for label in issue["labels"]}


def closed_issues(body, repo):
    """Numbers of the issues that a pull request says it closes ("Fixes #123")."""
    # The template has an example inside a comment, which does not count
    text = re.sub(r"<!--.*?-->", "", body or "", flags=re.DOTALL)
    pattern = (
        r"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?):?\s+"
        rf"(?:{re.escape(repo)}#|https://github\.com/{re.escape(repo)}/issues/|#)(\d+)\b"
    )
    return sorted({int(number) for number in re.findall(pattern, text, flags=re.IGNORECASE)})


def solves_accepted_issue(github, issue):
    """Tell if this is a pull request that closes an issue marked as accepted."""
    if "pull_request" not in issue:
        return False
    for number in closed_issues(issue["body"], github.repo)[:10]:
        try:
            if ACCEPTED_LABEL in label_names(github.issue(number)):
                return True
        except GitHubError as error:
            if error.status not in (404, 410):  # The issue does not exist, or was deleted
                raise
    return False


def is_bulk(activity, limits):
    """Apply the limits. Hidden activity (None) counts as bulk."""
    if activity is None:
        return True
    n_prs, n_repos = activity
    return n_prs >= limits["prs"] and n_repos >= limits["repos"]


def run(github, number, limits, exempt, active):
    """Check one issue or pull request. Returns True if it deserves the label."""
    issue = github.issue(number)
    author = issue["user"]
    if (
        author["type"] != "User"
        or issue["author_association"] in TEAM
        or author["login"].lower() in exempt
        or LABEL in label_names(issue)
    ):
        print(f"#{number}: skipped")
        return False

    flagged = is_bulk(github.recent_activity(author["login"], limits["days"]), limits)
    if flagged and solves_accepted_issue(github, issue):
        flagged = False

    if not flagged:
        print(f"#{number}: normal priority")
    elif active:
        github.flag(number)
        print(f"#{number}: low priority, label added")
    else:
        print(f"#{number}: low priority, but the bot is only testing: nothing done")
    return flagged


def read_limits(text):
    """Read the limits from a text with the format ``prs=<n> days=<n> repos=<n>``."""
    limits = dict(re.findall(r"(\w+)=(\d+)(?!\S)", text))
    if set(limits) != {"prs", "days", "repos"}:
        # Do not show the text: this message ends up in a public log
        raise ValueError("BULK_LIMITS must have the format: prs=<n> days=<n> repos=<n>")
    return {name: int(value) for name, value in limits.items()}


def main():
    if not os.environ.get("BULK_LIMITS"):
        print("::warning::The BULK_LIMITS secret is not set: nothing to do")
        return
    github = GitHub(
        os.environ.get("GITHUB_API_URL", "https://api.github.com"),
        os.environ["GITHUB_REPOSITORY"],
        os.environ["GITHUB_TOKEN"],
    )
    run(
        github,
        int(os.environ["NUMBER"]),
        read_limits(os.environ["BULK_LIMITS"]),
        set(os.environ.get("BULK_EXEMPT", "").lower().split()),
        active=os.environ.get("BULK_BOT") == "on",
    )


if __name__ == "__main__":
    try:
        main()
    except (GitHubError, ValueError) as error:
        sys.exit(f"::error::{error}")
