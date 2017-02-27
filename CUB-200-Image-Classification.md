In this tutorial we are going to train a classification model using the CUB-200-2011 dataset. This dataset contains 200 species of birds, each with roughly 30 training images and 30 testing images, and has become a staple for testing new ideas for fine-grained visual classification. 

## Download the dataset

You can find the dataset website [here](http://www.vision.caltech.edu/visipedia/CUB-200-2011.html). The dataset files are relatively small (about 1.3 GB when untared) and should easily fit on your machine.  

```
$ wget http://www.vision.caltech.edu/visipedia-data/CUB-200-2011/CUB_200_2011.tgz
$ tar -xzf CUB_200_2011.tgz
```

## Create the tfrecord files 

We will use the [tfrecords repo](https://github.com/visipedia/tfrecords) to create the tfrecord files that we can use to train and test the model. You'll need to clone that repo:
```
$ cd ~/code
$ git clone https://github.com/visipedia/tfrecords.git
```

## Data visualization

## Warm up training

## Full training

## Testing

## Further Reading