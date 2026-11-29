# Contributing

Thank you for your interest in DentalSurfaceKit.

## Issues are welcome

Please [open an issue](https://github.com/sansar7/DentalSurfaceKit/issues/new/choose) and pick the form that fits:

- **Bug report:** what you ran (the command or code), what you expected and what happened; the output of `dental-surfaces --version`; your macOS, Xcode and Swift versions; and the scan's DICOM transfer syntax, if you know it. Include the error message or the console output. File and folder names, including those inside error messages, and series descriptions can contain a patient's name: replace them (for example with `scan-folder`) before you paste, and remove user names from paths.
- **Question** about building, running or the methods in [docs/METHODS.md](docs/METHODS.md). Suggestions for the code or the documentation are welcome here too.
- **Commercial license request:** describe your organization and how you would like to use DentalSurfaceKit (see the README's [Licensing](README.md#licensing) section).

## Never share patient data

Do not attach or link patient scans, DICOM files, STL or other surfaces made from them, screenshots of patient images, or anything else that could identify a person, even if you believe it is anonymized. Issues are public. To show a problem, use the synthetic phantom (`Tools/SyntheticFixture/make_synthetic_cbct.py`), a public dataset whose license allows sharing, or a description of the scan's properties (scanner, voxel size, field of view, transfer syntax) without the data itself.

If you post patient data by mistake, edit or delete the comment at once, then say in the issue that you did, without repeating the data. GitHub keeps earlier versions of an edited comment, and anyone can read them. To remove one, open the comment's "edited" menu, choose the earlier version, then choose Options and "Delete revision from history". You can do this for your own comment, and so can the maintainer.

## Pull requests are not accepted yet

DentalSurfaceKit does not accept pull requests at the moment, so please do not open one; it will be closed without review. If you have found a fix, describe it in words in an issue instead, without pasting a patch or long passages of code; the maintainer writes every change himself. This may change later; this file will say so.

## Licensing of what you send

DentalSurfaceKit is source-available under the PolyForm Noncommercial License 1.0.0 ([LICENSE](LICENSE)), not open source. Anything you post in an issue may be read and used to improve the project. Describe fixes and suggestions in your own words rather than as code: code pasted into an issue comes without a license the project could use, so it is not copied into DentalSurfaceKit. Do not post code or text you do not have the right to share.

## Not a medical device

DentalSurfaceKit is for education and research and is not intended for any medical purpose. It is not validated for diagnostic use or treatment planning and is not FDA-cleared or CE- or UKCA-marked. Reports about clinical results are useful as bug reports, but they do not make the software suitable for clinical use.
