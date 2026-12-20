1. Edit and multi_edit should keep the same file permissions.
   Currently, if an executable shell script is edited, it's not
   executable afterwards.

2. Add a small delay (3s) when the "not in docker" warning banner
   is printed.

3. The live reasoning box does not always fit nicely in the terminal.
   The scrolling looks strange. Dunno if it's easy to fix.

4. The spinner is not spinning most of the time.
