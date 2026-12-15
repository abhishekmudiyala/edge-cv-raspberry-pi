Put one folder per person here, each with a few clear face photos:

```
known_faces/
  alice/  1.jpg 2.jpg 3.jpg
  bob/    1.jpg 2.jpg
```

Then run `python -m edgecv.enroll` to build `faces.npz`. Photos are git-ignored.
