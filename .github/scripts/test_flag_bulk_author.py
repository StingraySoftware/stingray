"""Tests of the script that flags bulk contributions.

Run with ``python -m unittest discover -s .github/scripts``. No network needed:
a small local web server plays the part of GitHub. The limits used here are
made up, and are not the real ones.
"""

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import flag_bulk_author as bot

LIMITS = {"prs": 4, "days": 7, "repos": 2}
HIDDEN = {"message": "Validation Failed", "errors": [{"message": "The users cannot be searched"}]}


def found(n_prs, n_repos):
    """Search result with ``n_prs`` pull requests spread over ``n_repos`` projects."""
    items = [{"repository_url": f"https://x/{i % n_repos}"} for i in range(n_prs)]
    return 200, {"total_count": n_prs, "incomplete_results": False, "items": items}


class FakeGitHub(BaseHTTPRequestHandler):
    """Answers with the issues and search results stored in the server object."""

    def reply(self, status, data):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/search/issues":
            query = parse_qs(url.query)
            self.server.queries.append(query["q"][0])
            status, data = self.server.search
            if "items" in data:
                start = 100 * (int(query["page"][0]) - 1)
                data = {**data, "items": data["items"][start : start + 100]}
            self.reply(status, data)
        else:
            number = int(url.path.split("/")[-1])
            issue = self.server.issues.get(number)
            self.reply(200 if issue else 404, issue or {"message": "Not Found"})

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.posts.append((self.path.split("/")[-1], data))
        self.reply(201, {})

    def log_message(self, *args):
        pass


class TestBot(unittest.TestCase):
    def setUp(self):
        self.server = HTTPServer(("127.0.0.1", 0), FakeGitHub)
        self.server.posts, self.server.queries = [], []
        self.server.search = found(4, 2)
        self.server.issues = {
            1: self.item(),
            2: self.item(labels=[{"name": "accepted"}]),
            3: self.item(labels=[{"name": "bug"}]),
        }
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.github = bot.GitHub(
            f"http://127.0.0.1:{self.server.server_port}", "org/repo", "token", wait=0
        )

    @staticmethod
    def item(**changes):
        item = {
            "user": {"login": "someone", "type": "User"},
            "author_association": "NONE",
            "labels": [],
            "body": "",
        }
        return {**item, **changes}

    def run_bot(self, active=True, exempt=()):
        return bot.run(self.github, 1, LIMITS, exempt, active)

    def test_limits(self):
        """Only many pull requests in many projects count as bulk."""
        for n_prs, n_repos, expected in [(4, 2, True), (3, 2, False), (50, 1, False)]:
            with self.subTest(n_prs=n_prs, n_repos=n_repos):
                self.server.search = found(n_prs, n_repos)
                self.assertEqual(self.run_bot(active=False), expected)

    def test_projects_beyond_first_page(self):
        """Search results come 100 at a time: projects on later pages count too."""
        status, data = found(101, 1)
        data["items"][-1] = {"repository_url": "https://x/another"}
        self.server.search = status, data
        self.assertTrue(self.run_bot(active=False))

    def test_bulk_author_gets_label_and_comment(self):
        """The bot adds the label and one comment, and neither shows numbers."""
        self.assertTrue(self.run_bot())
        self.assertEqual([p[0] for p in self.server.posts], ["labels", "comments"])
        self.assertEqual(self.server.posts[0][1], {"labels": ["low-priority"]})
        self.assertNotRegex(self.server.posts[1][1]["body"], r"\d")

    def test_log_only_mode_writes_nothing(self):
        """While testing, the bot decides but does not touch the issue."""
        self.assertTrue(self.run_bot(active=False))
        self.assertEqual(self.server.posts, [])

    def test_hidden_activity_is_bulk(self):
        """An author that GitHub refuses to search is treated as bulk."""
        self.server.search = 422, HIDDEN
        self.assertTrue(self.run_bot())

    def test_github_errors_are_not_bulk(self):
        """A GitHub problem stops the bot, instead of flagging the author."""
        incomplete = {"total_count": 0, "incomplete_results": True, "items": []}
        answers = [(403, {}), (500, {}), (422, {"message": "Bad query"}), (200, incomplete)]
        for answer in answers:
            with self.subTest(answer=answer):
                self.server.search = answer
                with self.assertRaises(bot.GitHubError):
                    self.run_bot()
        self.assertEqual(self.server.posts, [])

    def test_people_never_flagged(self):
        """Maintainers, GitHub apps, exempt names and flagged items are skipped."""
        cases = [
            {"author_association": "MEMBER"},
            {"user": {"login": "dependabot[bot]", "type": "Bot"}},
            {"user": {"login": "Friend", "type": "User"}},
            {"labels": [{"name": "low-priority"}]},
        ]
        for changes in cases:
            with self.subTest(changes=changes):
                self.server.issues[1] = self.item(**changes)
                self.assertFalse(self.run_bot(exempt={"friend"}))
        self.assertEqual(self.server.queries, [])

    def test_only_accepted_issues_exempt_a_pull_request(self):
        """A pull request escapes only by closing an issue labelled ``accepted``."""
        cases = [
            ("Fixes #2", True, False),
            ("closes: https://github.com/org/repo/issues/2", True, False),
            ("Fixes #3", True, True),
            ("Fixes #99", True, True),
            ("See #2", True, True),
            ("<!-- Fixes #2 --> my change", True, True),
            (None, True, True),
            ("Fixes #2", False, True),
        ]
        for body, is_pr, expected in cases:
            with self.subTest(body=body, is_pr=is_pr):
                changes = {"pull_request": {}} if is_pr else {}
                self.server.issues[1] = self.item(body=body, **changes)
                self.assertEqual(self.run_bot(active=False), expected)

    def test_read_settings(self):
        """Limits are read by name, and a typo in them is an error."""
        self.assertEqual(bot.read_limits("prs=4 days=7 repos=2"), LIMITS)
        for text in ["prs=4 days=7", "4 7 2", "prs=4 days=7 repos=two"]:
            with self.subTest(text=text), self.assertRaises(ValueError) as error:
                bot.read_limits(text)
            self.assertNotIn("4", str(error.exception))


if __name__ == "__main__":
    unittest.main()
