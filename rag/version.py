"""Single source of truth for the WiseNtry AI release version.

Health, the HTTP server banner and ``rag.__version__`` all read
these constants; bump here only.  (The health payload previously
hard-coded a stale release string in two places.)
"""

RELEASE_VERSION = "15.19.0"
DISPLAY_VERSION = "v15.19"
