# Dataset setup

This project uses the **SMS Spam Collection** from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection). UCI describes it as SMS messages labeled as spam or legitimate (`ham`) and lists the dataset under **CC BY 4.0**. It contains 5,574 messages according to UCI's dataset description.

## Download and place the file

1. Open the [UCI dataset page](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) and download the dataset archive.
2. Extract the archive.
3. Copy the file named `SMSSpamCollection` into this `data/` folder. The source file is tab-separated and has no header row: each row contains a label (`ham` or `spam`), a tab, and the message.
4. Keep the downloaded file local. The project's `.gitignore` excludes local CSV data; this original file is also intentionally not added to Git.
5. Run the inspection script from the project root:

   ```powershell
   python -m src.inspect_data
   ```

   You can also pass a different source file path:

   ```powershell
   python -m src.inspect_data path\to\SMSSpamCollection
   ```

## Attribution

Almeida, T. A., & Hidalgo, J. M. (2011). *SMS Spam Collection* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84

Review the source page and included dataset notes before reuse or redistribution. The dataset is a research collection and may not represent current spam messages or every language and region.
