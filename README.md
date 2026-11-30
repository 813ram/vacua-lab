# Vacua research dashboard

Double-click **Open Vacua.command** on macOS to start or reopen the dashboard. It opens at [127.0.0.1:8765](http://127.0.0.1:8765/). The app requires Python 3.10 or later and uses the standard library. To start it from a terminal in this folder, run `python3 -B server.py`.

**Overview** shows the active or selected run. Open a stage to see its checks, or select a point on the prediction plot to inspect a flux assignment. **New run** lets you change the target superpotential window, the string coupling limit, and the construction budget. Use **Run history** to revisit a calculation or download its numerical report from the overview.

**Suggest a change** saves a note with its run and stage. From a candidate detail it also fills in the assignment ID. Ask Codex in this workspace to “review my suggestions” when you want it to act on your feedback. The **Suggestions** view shows open and reviewed notes across runs. Runs, notes and reports persist in `.lab-data/`.

The live experiment runs a deterministic inverse search on one mirror-quintic phase. **Method & scope** explains the radial stability check and the open physics questions. The bundled [pipeline guide](pipeline/README.md) documents the wider research framework and its command-line entry points.
