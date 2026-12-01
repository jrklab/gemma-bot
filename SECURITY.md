# Security

## Reporting a vulnerability

Please report it privately, not in a public issue: use **Report a vulnerability** on the
repository's Security tab ([GitHub's private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability)). Say what an attacker could
do, and how to reproduce it. You should hear back within a week.

## What to know before running gemma-bot

gemma-bot drives real motors, and its executors are built for a trusted local network:

- **The executor has no login.** Anyone who can reach its port can read the cameras, change the
  mode and move the robot: the `/v1` API, the web page, and its WebSocket.
- **It listens on every network interface** (`--host 0.0.0.0` by default, port 8000, and 8443 for
  HTTPS when given a certificate). On a computer that's on a shared network, pass
  `--host 127.0.0.1`, or keep the robot on its own network: LeKiwi's Pi hotspot or a cable
  ([`docs/setup/lekiwi.md`](docs/setup/lekiwi.md)).
- **Never expose an executor to the internet,** by port forwarding or otherwise. To reach a robot
  from elsewhere, use a VPN or an SSH tunnel.
- **The model servers** ([llama.cpp](https://github.com/ggml-org/llama.cpp), [`docs/setup/computer.md`](docs/setup/computer.md)) have no login either; keep them on
  the brain's own computer or a trusted network.
- **The certificate in LeKiwi's setup is self-signed** and only there because browsers allow
  [WebXR](https://developer.mozilla.org/en-US/docs/Web/API/WebXR_Device_API) (the VR page, `/vr` on 8443) only over HTTPS. It encrypts the link; it doesn't identify
  the robot.

A vulnerability in gemma-bot's own code is in scope, for example a way around the executor's
command checks (reach, speed, joint limits, the floor guard, the brain's heartbeat) or a way to
run code on the computer through the API. That the executor has no login is known (above) and by design for now.
