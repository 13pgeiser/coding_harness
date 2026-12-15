Integrate pyinstaller.

The goal is to create a single file executable.

I guess pyinstall should end up in requirement-dev.txt.

"make release" should compile the single file exe.
"make install" should depend on "release" and copy the final exe
in ~/bin

You may have to update AGENTS.md and README.md
Once you're done, please commit you changes.
