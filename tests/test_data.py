from graphloc.data import files_in_patch

PATCH = """diff --git a/src/flask/app.py b/src/flask/app.py
--- a/src/flask/app.py
+++ b/src/flask/app.py
@@ -1 +1 @@
-x
+y
diff --git a/src/flask/helpers.py b/src/flask/helpers.py
--- a/src/flask/helpers.py
+++ b/src/flask/helpers.py
@@ -1 +1 @@
-a
+b
"""


def test_files_in_patch_order_and_dedup():
    assert files_in_patch(PATCH) == ["src/flask/app.py", "src/flask/helpers.py"]
    assert files_in_patch(PATCH + PATCH) == ["src/flask/app.py", "src/flask/helpers.py"]


def test_files_in_patch_empty():
    assert files_in_patch("") == []
