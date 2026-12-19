# Motion estimation with macroblock matching

**Python · Computer vision**

How can a sequence of still images reveal movement? This project estimates displacement between video frames by matching blocks of pixels.

## Reading a motion vector

A block in one frame is compared with candidate regions in another. The offset to the selected match gives a motion vector. For example, under a right-positive coordinate convention, a match from x = 40 to x = 46 represents a horizontal displacement of six pixels.

## Where matching becomes ambiguous

- **Flat regions** can have many equally plausible matches.
- **Repeating textures** can produce a convincing match at the wrong position.
- **Occlusion** can remove the corresponding region from the next frame entirely.

A useful way to assess the estimates is to compare motion around a distinctive corner with motion on a uniform background.

---

[More projects by Vedang Goyal](https://github.com/weydoo)
