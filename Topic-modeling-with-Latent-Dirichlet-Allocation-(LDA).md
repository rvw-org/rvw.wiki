

In this demo, we will take a look at the topic modeling problem.
For this, we will use Latent Dirichlet Allocation (LDA) method implemented in Vowpal Wabbit (VW).


## Dataset

Here we prepare our dataset. We consider the WebKB dataset. 
It consists of web pages collected from various Universities and manually classified into seven different classes (topics).
Original reference: [The 4 Universities Data Set](http://www.cs.cmu.edu/afs/cs.cmu.edu/project/theo-20/www/data/)

We use a preprocessed version of this dataset from Ana Cardoso-Cachopo PhD [thesis](http://ana.cachopo.org/datasets-for-single-label-text-categorization).

```r
data_url <- "http://ana.cachopo.org/datasets-for-single-label-text-categorization/webkb-test-stemmed.txt"
lda_data <- read.delim(file = data_url, header = F, stringsAsFactors = F)
names(lda_data) <- c("topic", "text")
```

Clear out empty lines.

```r
lda_data <- lda_data[!(lda_data$text == ""), ]
# Prepare a vocabulary from all documents.
lda_vocab <- sort(unique(unlist(strsplit(lda_data$text, " "))))
```

In order to use VW LDA algorithm, we have to convert plain text to `"word:word_count word:word_count ..."` format.
Also, we replace the words with their indexes in the vocabulary.
This is needed if we want to easily decode feature hashes later and show topics in a human-readable format.

```r
lda_data$features <- sapply(lda_data$text, function(x) {
    splitted_words <- unlist(strsplit(x, " "))
    counted_words <- aggregate(data.frame(count=splitted_words), list(word=splitted_words), length)
    res_str <- paste0(apply(counted_words, 1, function(x){
        paste0( (which(lda_vocab == x[["word"]]) - 1) , ":", as.numeric(x[["count"]]))
        # Or use this if no replacement with index is needed:
        # paste0(x[["word"]], ":", as.numeric(x[["count"]]))
    }),
    collapse = " ")
    res_str
})
```

Calculate required number of bits (b) for feature hashes range: [0, 2^(b) - 1].

```r
bits <- ceiling(log2(length(lda_vocab)))
```

Total number of unique documents in data

```r
num_docs <- as.numeric(nrow(lda_data))
```

## LDA model

Now we can set up a LDA model.

```r
library(rvw)
lda_model <- vwsetup(feature_params = list(bit_precision=bits),
                     optimization_params = list(initial_t=1, power_t=0.5), # Parameters for learning rate schedule
                     option = "lda", # Enable LDA algorithm
                     num_topics = 7, # Specify the number of topics to learn (the same as were manually classified)
                     lda_D = num_docs, 
                     minibatch = 16) # Analyze 16 documents at a time
```

And start learning a set of topics.

```r
vwtrain(vwmodel = lda_model,
        data = lda_data,
        namespaces = list(" " = "features"),
        fixed = "features")
```

```r
#> Converting data.frame to VW format
#> Starting VW training session
#> VW v8.6.1
#> Using data file: /var/folders/yx/6949djdd3yb4qsw7x_95wfjr0000gn/T//RtmpTjLMLl/train.vw
#> Using model file: /var/folders/yx/6949djdd3yb4qsw7x_95wfjr0000gn/T//RtmpTjLMLl/vw_1552856407_mdl.vw
#> Command line parameters: 
#> --bit_precision 13 --initial_t 1 --lda 7 --lda_D 1383 --minibatch 16 -d /var/folders/yx/6949djdd3yb4qsw7x_95wfjr0000gn/T//RtmpTjLMLl/train.vw -f /var/folders/yx/6949djdd3yb4qsw7x_95wfjr0000gn/T//RtmpTjLMLl/vw_1552856407_mdl.vw --passes 1
#> final_regressor = /var/folders/yx/6949djdd3yb4qsw7x_95wfjr0000gn/T//RtmpTjLMLl/vw_1552856407_mdl.vw
#> Num weight bits = 13
#> learning rate = 0.5
#> initial_t = 1
#> power_t = 0.5
#> using no cache
#> Reading datafile = /var/folders/yx/6949djdd3yb4qsw7x_95wfjr0000gn/T//RtmpTjLMLl/train.vw
#> num sources = 1
#> average  since         example        example  current  current  current
#> loss     last          counter         weight    label  predict features
#> 9.273990 9.273990            1            1.0     none        0        7
#> 9.196482 9.118975            2            2.0     none        0       50
#> 9.179663 9.162844            4            4.0     none        0       73
#> 9.128222 9.076782            8            8.0     none        0      243
#> 9.121342 9.114461           16           16.0     none        0       44
#> 8.592390 8.063438           32           32.0     none        0       96
#> 8.118456 7.644523           64           64.0     none        0       35
#> 7.789405 7.460354          128          128.0     none        0       38
#> 7.596602 7.403800          256          256.0     none        0      202
#> 7.485731 7.374860          512          512.0     none        0      211
#> 7.359815 7.233898         1024         1024.0     none        0      144
#>
#> finished run
#> number of examples = 1383
#> weighted example sum = 1383.000000
#> weighted label sum = 0.000000
#> average loss = 7.323065
#> total feature number = 109606
```

Here we get our topic predictions for each word from regressor values.

```r
vwout <- vwaudit(vwmodel = lda_model)
head(vwout)
```

```r
#>      Names Hashes         V1          V2         V3         V4          V5          V6         V7
#> 1 \t ^1407   1407 48.8406982  2.97931004 0.00665106 0.00330035 4.21183e-01  0.00190552 0.00792400
#> 2 \t ^1680   1680 20.0664005  0.00124854 0.00123197 0.00108643 1.35480e-02  0.00204647 0.00100783
#> 3 \t ^1729   1729 74.5641022  0.55646598 0.00126850 0.00119094 5.73624e-03  0.00317208 0.00581207
#> 4 \t ^1952   1952  0.0497879 43.33309937 0.01411820 0.00152788 1.08711e+02  0.45369101 0.00735345
#> 5 \t ^3186   3186  0.1513140 25.38100052 0.00758516 0.01257420 3.15365e-02 99.78800201 0.02877380
#> 6 \t ^4417   4417  0.0120141  3.84102011 0.00175174 0.00256764 1.60846e-02  0.47200200 0.00158950
```

Each line of vwout corresponds to a single feature (a single word in our case). Output contains following columns:

- Names - feature names
- Hashes - feature hashes
- V1-V7 - Regressor values for each topic


Now we need to post-process this output to get final word - topic correspondences.
First, filter out zero valued features.

```r
selected_rows <- apply(vwout[, 3:9], 1, function(x) {
    !all(x == 0)
})
vwout<- vwout[selected_rows,]
```

And finaly:

1. Connect words from prepared vocabulary with feature hashes from our model.
2. Connect words with a maximum valued topic prediction.

```r
lda_results <- data.frame(
    word = lda_vocab,
    topic = apply(vwout[order(vwout$Hashes), 3:9], 1, function(x) {
        which.max(x)
    }),
    value = apply(vwout[order(vwout$Hashes), 3:9], 1, function(x) {
        max(x)
    })
)

head(lda_results)
```

```r
#>             word topic     value
#> 1048         aaa     1  0.379842
#> 629         aaai     6 51.578602
#> 3754       aaron     5  2.609440
#> 15766        abc     2  1.346510
#> 21340 abdelsalam     7  0.913411
#> 802         abil     2 67.703903
```
