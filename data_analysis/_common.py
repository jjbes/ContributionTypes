import numpy as np
import krippendorff

# Retrieve a list of the unique annotated labels 
def get_unique_labels(annotations):
    all_labels = []
    for annotation in annotations:
            all_labels.extend(annotation)
    return sorted(set(all_labels))

# Compute Krippendorff
def compute_krippendorff(matrix, granularity='global'):
    if granularity == 'global':
        # Matrix shape : [items, raters, labels] -> [raters, items * labels]
        matrix_t = matrix.transpose(1, 0, 2).reshape(matrix.shape[1], -1)
        alpha = krippendorff.alpha(reliability_data=matrix_t, level_of_measurement='nominal')
        return float(alpha)
    
    if granularity == 'labels':
        alphas = []
        for label_ratings in matrix:
            label_ratings_t = np.array(label_ratings).T
            nb_unique_labels = len([value for value in np.unique(label_ratings_t) if not np.isnan(value)])
            if nb_unique_labels == 2:
                alpha = krippendorff.alpha(reliability_data=label_ratings_t, level_of_measurement='nominal')
                alphas.append(float(alpha))
            else:
                alphas.append(np.nan)
        return alphas

# Convert annotations to a rating matrix
def generate_rating_matrix(annotations_df, unique_labels, granularity="global"):
    num_items = annotations_df.shape[0]
    num_raters = annotations_df.shape[1]
    num_labels = len(unique_labels)
    
    if granularity == 'global':
        # Global rating matrix
        matrix = np.full((num_items, num_raters, num_labels), np.nan, dtype=float)

        for i_item, item in annotations_df.iterrows():
            for i_rater, rater in enumerate(annotations_df.columns):
                annotation = item[rater]
                if annotation:
                    for i_label, unique_label in enumerate(unique_labels):
                        matrix[i_item, i_rater, i_label] = 1 if unique_label in annotation else 0

    if granularity == "labels":
        matrix = []
        for unique_label in unique_labels:
            label_ratings = np.full((num_items, num_raters), np.nan, dtype=float)
            for i_item, item in annotations_df.iterrows():
                for i_rater, rater in enumerate(annotations_df.columns):
                    annotation = item[rater]
                    if annotation:
                        label_ratings[i_item, i_rater] = 1 if unique_label in annotation else 0
            matrix.append(label_ratings)

    return matrix

def compute_agreement(annotations, columns=[], granularity='global'):
    unique_labels = get_unique_labels(annotations[annotations.keys()[0]])
    annotations_df = annotations[columns]
    rating_matrix = generate_rating_matrix(annotations_df, unique_labels, granularity=granularity)
    return compute_krippendorff(rating_matrix, granularity=granularity)

# Map labels of the typology to the new names
def update_labels(example, grouping_strategy):
    if not example:
        return None
    
    return list(sorted(set([
        grouping_strategy[label] if label in grouping_strategy else label
        for label in example
    ])))