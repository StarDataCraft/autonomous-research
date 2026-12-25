# Limitations

- **Mathematics:** elementwise algebra, sums, products, logs, indexed symbols and simple derivatives. No integrals, general expectations, matrix calculus or proofs. All dimensions are tested at size 3, so an error that depends on unequal dimensions can escape the numeric check. Domain rules cover diffusion marginals, ELBO, reparameterization and cross-entropy.
- **Claims:** extraction uses cue words. Sources are not fetched or read automatically.
- **Japanese:** checks cover integrity, terminology and mechanical style. Naturalness needs a native technical editor. The sample drafts were written by Claude.
- **Figures:** resolution, captions, references and rights records are checked; the content of an image is not.
- **Export:** no MathType objects. Not opened in Microsoft Word. LibreOffice shows `¿` or `∨` in some aligned or conditional formulas; the OMML there holds the correct symbols. Index, ruby and publisher style files are not supported.
- **Word proofs:** the round trip is tested by editing the file programmatically, not in Microsoft Word. The 22 source corrections of the sample were written by Claude; those the checks did not raise come from its reading of the text.
- **Reviewer names** are recorded, not authenticated.

# Roadmap

1. Trial with a real author chapter in its original format, plus a check of the DOCX in Word and MathType.
2. Review of 50 sample passages by a native Japanese technical editor; tune the lint rules on that feedback.
3. LaTeX macro handling and author-made Word files, with a held-out test set.
4. More rule packs: GAN optimum, score matching, Gaussian KL, flow change of variables; unequal dimension sizes.
5. Source import from a reference manager, with excerpts attached to evidence records.
