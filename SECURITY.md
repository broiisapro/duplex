# Security

## Report a problem

Please report a security problem privately: on the repository's **Security** tab, choose **Report a vulnerability**. If that button isn't there, open an issue that asks for a private way to reach the maintainer, without any detail of the problem.

Say what you found, how to reproduce it and what someone could do with it. This is a personal project, so there is no promised response time and no reward, but reports are read and fixes are credited if you want.

Only the latest code on `main` is fixed.

## What this project is meant for

Duplex is meant to run on your own machine, on a network you trust. It has no user accounts.

- The agent, the demo clinic, the web page and the LiveKit and Jaeger containers listen only on the machine itself, as set up here. LiveKit uses its published development keys, so **don't change that** to reach it from another computer without giving it keys of your own.
- Every call leaves a trace in `runs/` with what was said and the timings, whether or not it is recorded. Phone numbers and email addresses are masked there; names spoken aloud are not.
- Audio is recorded only when the caller ticks the consent box, and stays in `recordings/` on the machine that runs the agent.
- The language model runs locally by default. If you set the optional remote provider, what callers say is sent to it.
- The demo clinic holds made-up data. Don't put real patient or customer data into it.
