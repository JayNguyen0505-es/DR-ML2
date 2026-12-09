# Transfer to the user's Mac

The delivery is a local Git repository on branch `main` plus `DR-ML2.bundle`. No push or credential lookup is performed by the packaging workflow.

After copying the bundle to the Mac:

```sh
git clone -b main DR-ML2.bundle DR-ML2
cd DR-ML2
git bundle verify ../DR-ML2.bundle
```

Inspect `git log --oneline` and run the CPU checks using a compatible local environment. The automatically created `origin` points to the local bundle, so replace it with the user's GitHub URL when ready to push, using the user's own credentials. No remote URL or authentication material is shipped. Dataset and checkpoint transfer is separate and subject to their licenses; the bundle contains only code, configs, aggregate results and documentation.
