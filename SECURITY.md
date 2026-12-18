# Security policy

## Reporting a vulnerability

Please do not report security problems in public issues, discussions or pull requests.

Use GitHub's private vulnerability reporting instead: open the **Security** tab of this
repository and choose **Report a vulnerability**
([direct link](https://github.com/Yaman-yagiz/akort/security/advisories/new)). Include
what you found, the version or commit, how to reproduce it, and the impact you expect.

Akort is maintained by one person in their own time. You can expect an
acknowledgement within a week. Please allow a reasonable time for a fix before you
disclose the issue publicly. We agree on a disclosure date together, and you are credited
in the release notes unless you prefer otherwise.

## Supported versions

Security fixes go into the latest release on the `main` branch. Older releases do not
get backports; upgrade to the latest release (see [docs/install.md](docs/install.md#upgrading)).

## Scope and deployment model

Akort is designed to run on one machine for one team, inside a trusted network: a
workstation, or an office server reachable only from the office network. It is not
hardened to face the public internet. Before you expose an install beyond a trusted
network, read [docs/security.md](docs/security.md), which lists the protections that
exist and the known limits.

Reports about the following are welcome and in scope:

- bypassing authentication, project roles or API token scopes;
- reading another project's data, secrets or files;
- executing commands or starting containers that are not versioned templates;
- escaping a job container or reaching services it should not reach;
- leaking secrets (Hugging Face tokens, storage credentials, API keys) into responses,
  logs or exports.

Known limits that are documented in [docs/security.md](docs/security.md) are not
vulnerabilities by themselves, but we are glad to hear ideas to close them.
