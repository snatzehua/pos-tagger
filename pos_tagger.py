def estimate_output_probabilities(train_file, tag_file, output_file, delta=0.1):
    word_tag_counts     = {}        # count(x = w -> y = j)
    word_tag_probs      = {}        # P(x = w -> y = j|y=j)
    tag_counts          = {}        # count(y = j)
    vocab               = set()     # distinct words 

    # === Load tag order from twitter_tags.txt ===
    with open(tag_file, 'r') as f:
        tag_list = [line.strip() for line in f if line.strip()]
        for tag in tag_list:
            tag_counts[tag] = 0

    with open(train_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            word, tag = line.split('\t')

            if word not in word_tag_counts:
                word_tag_counts[word] = {}
                word_tag_probs[word] = {}
            
            if tag not in word_tag_counts[word]:
                word_tag_counts[word][tag] = 0

            word_tag_counts[word][tag] += 1

            tag_counts[tag] += 1

            vocab.add(word)

        word_tag_counts['<UNK>'] = {}
        word_tag_probs['<UNK>'] = {}

    num_words = len(vocab)

    with open(output_file, 'w') as f_out:
        for word in sorted(word_tag_counts.keys()):
            for tag in tag_list:
                count = word_tag_counts[word].get(tag, 0)
                prob = (count + delta) / (tag_counts[tag] + delta * (num_words + 1))
                f_out.write(f"{word}\t{tag}\t{prob:.6f}\n")

        # Also write <UNK> for all tags in order
        for tag in tag_list:
            prob = delta / (tag_counts[tag] + delta * (num_words + 1))
            f_out.write(f"<UNK>\t{tag}\t{prob:.6f}\n")

def load_output_probs(filename):
        word_tag_probs = {}
        with open(filename, 'r') as f:
            for line in f:
                word, tag, prob = line.strip().split('\t')
                if word not in word_tag_probs:
                    word_tag_probs[word] = {}
                word_tag_probs[word][tag] = float(prob)
        return word_tag_probs

def naive_predict(in_output_probs_filename, in_test_filename, out_prediction_filename):
    delta = 0.1

    estimate_output_probabilities('./project_files/twitter_train.txt',
                              './project_files/twitter_tags.txt',  
                              in_output_probs_filename,
                              delta=delta)
    
    word_tag_probs = load_output_probs(in_output_probs_filename)

    with open(in_test_filename, 'r') as f_in, open(out_prediction_filename, 'w') as f_out:
        for line in f_in:
            line = line.strip()
            if not line:
                f_out.write('\n')
                continue

            word = line

            tag_probs = word_tag_probs.get(word, word_tag_probs.get('<UNK>', {}))

            best_tag = max(tag_probs, key=tag_probs.get)

            f_out.write(f"{best_tag}\n")

    
    pass

def naive_predict2(in_output_probs_filename, in_train_filename, in_test_filename, out_prediction_filename):
    
    # Part 1: Compute (count(y=j) + delta) / ((num_words+1) + delta * num_tags)
    tag_counts  = {}    # Count(y = j)
    delta       = 0.1   # Smoothing factor
    num_words   = 0     # num_words
    tag_set     = set() # distinct tags

    with open(in_train_filename, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            _, tag = line.split('\t')
            if tag not in tag_counts:
                tag_counts[tag] = 0
            tag_counts[tag] += 1
            num_words += 1
            tag_set.add(tag)

    num_tags = len(tag_set) # num_tags

    smoothed_tag_probs = {
        tag: (tag_counts[tag] + delta) / (num_words + 1 + delta * num_tags) for tag in tag_set
    }

    # Part 2: Load P(x = w | y = j) = b_j(w) from naive_output_prob.txt
    word_tag_probs = {}
    with open(in_output_probs_filename, 'r') as f:
        for line in f:
            word, tag, prob = line.strip().split('\t')
            if word not in word_tag_probs:
                word_tag_probs[word] = {}
            word_tag_probs[word][tag] = float(prob)
    
    # Finding j*
    with open(in_test_filename, 'r') as f_in, open(out_prediction_filename, 'w') as f_out:
        for line in f_in:
            word = line.strip()

            if not word:
                f_out.write('\n')
                continue

            tag_scores = {}

            for tag in tag_set:
                pw_given_tag = word_tag_probs[(word if word in word_tag_probs else '<UNK>')][tag]
                tag_scores[tag] = pw_given_tag * smoothed_tag_probs[tag]

            best_tag = max(tag_scores, key=lambda tag : tag_scores[tag])
            f_out.write(f"{best_tag}\n")

from collections import defaultdict

def output_probs(in_train_filename, tag_filename, out_output_probs_filename, out_trans_probs_filename, delta=0.1):

    word_tag_counts     = defaultdict(lambda: defaultdict(int))
    transition_counts   = defaultdict(lambda: defaultdict(int))
    tag_counts          = defaultdict(int)
    vocab               = set()

    with open(tag_filename, 'r') as f:
        tag_list = [line.strip() for line in f if line.strip()]

    with open(in_train_filename, 'r') as f:
        prev_tag = '*' #START token
        for line in f:
            line = line.strip()

            if not line:
                transition_counts[prev_tag]['STOP'] += 1
                tag_counts[prev_tag] += 1
                prev_tag = '*' #reset to START token for the next sentence
                continue

            word, tag = line.split('\t')
            vocab.add(word)
            word_tag_counts[word][tag] += 1
            transition_counts[prev_tag][tag] += 1
            tag_counts[prev_tag] += 1
            prev_tag = tag

    vocab_size = len(vocab)
    tag_size = len(tag_list)

    with open(out_output_probs_filename, 'w') as f:
        for word in sorted(word_tag_counts.keys()):
            for tag in tag_list: 
                count = word_tag_counts[word].get(tag, 0)
                prob = (count + delta) / (tag_counts[tag] + delta *(vocab_size +1))
                f.write(f"{word}\t{tag}\t{prob:.6f}\n")
            
        for tag in tag_list: #UNK word emission probability
            prob = delta / (tag_counts[tag] + delta * (vocab_size + 1))
            f.write(f"<UNK>\t{tag}\t{prob:.6f}\n")

    with open(out_trans_probs_filename, 'w') as f:
        all_tags = ['*'] + tag_list + ['STOP']
        for prev_tag in all_tags:
            if prev_tag == 'STOP':
                continue #no transitions from STOP
            for curr_tag in all_tags:
                if curr_tag == '*':
                    continue #no transitions to START
                count = transition_counts[prev_tag][curr_tag]
                prob = (count + delta) / (tag_counts[prev_tag] + delta * tag_size)
                f.write(f"{prev_tag}\t{curr_tag}\t{prob:.6f}\n")

output_probs('./project_files/twitter_train.txt', './project_files/twitter_tags.txt', './project_files/output_probs.txt', './project_files/trans_probs.txt', delta=0.1)

def viterbi_predict(in_tags_filename, in_trans_probs_filename, in_output_probs_filename, in_test_filename,
                    out_predictions_filename):
    
    transition_probs = defaultdict(dict)
    emission_probs = defaultdict(dict)
    
    with open(in_tags_filename, 'r') as f:
        tag_list = [line.strip() for line in f if line.strip()]

    with open(in_output_probs_filename, 'r') as f:
        for line in f:
            if line:
                word, tag, prob = line.strip().split('\t')
                emission_probs[word][tag] = float(prob)

    with open(in_trans_probs_filename, 'r') as f:
        for line in f:
            prev_tag, curr_tag, prob = line.strip().split('\t')
            transition_probs[prev_tag][curr_tag] = float(prob)

    def get_emission(word, tag): #helper function to get emission probability
        if word in emission_probs and tag in emission_probs[word]:
            return emission_probs[word][tag]
        return emission_probs["<UNK>"][tag]
        
    with open(in_test_filename, 'r') as f:
        lines = f.readlines()
        sentences = []
        sentence = []

        for line in lines:
            line = line.strip()
            if not line:
                if sentence:
                    sentences.append(sentence)
                    sentence = []
            else:
                sentence.append(line)
        if sentence:
            sentences.append(sentence)

    with open(out_predictions_filename, 'w') as f:
        for words in sentences:
            n = len(words)
            v = [{} for _ in range(n)]
            backpointer = [{} for _ in range(n)]

            for tag in tag_list:
                v[0][tag] = transition_probs['*'][tag] * get_emission(words[0], tag)
                backpointer[0][tag] = '*'

            for t in range(1, n):
                for curr_tag in tag_list:
                    max_prob = 0.0
                    best_prev = None
                    for prev_tag in tag_list:
                        value = transition_probs[prev_tag][curr_tag] * get_emission(words[t], curr_tag) 
                        prob = v[t-1][prev_tag] * value
                        if prob > max_prob:
                            max_prob = prob
                            best_prev = prev_tag
                    v[t][curr_tag] = max_prob
                    backpointer[t][curr_tag] = best_prev
            
            max_final_prob = 0.0
            best_final_tag = None
            for tag in tag_list:
                prob = v[n-1][tag] * transition_probs[tag]["STOP"]
                if prob > max_final_prob:
                    max_final_prob = prob
                    best_final_tag = tag

            best_path = [best_final_tag]
            for t in range(n-1, 0, -1):
                best_path.insert(0, backpointer[t][best_path[0]])

            for tag in best_path:
                f.write(f"{tag}\n")
            f.write("\n")

num_words = { #set of known number words
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
    "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty", "sixty",
    "seventy", "eighty", "ninety", "hundred", "thousand", "million", "billion"}

url_start = {"http://", "https://", "www."}

def is_number(word):
    if word == "<3": #filter out "<3" as it is a known exception
        return False
    return any(c.isdigit() for c in word) or (word in num_words)

def normalise_token(token):
    token = token.lower()

    if token.startswith("@") and len(token) > 1:
        return "@USER"
    
    if any((prefix in token) for prefix in url_start):
        return "URL"
    
    if is_number(token):
        return "NUMBER"
    
    return token

def output_probs2(in_train_filename, tag_filename, out_output_probs_filename, out_trans_probs_filename, delta=0.1):
    
    with open(tag_filename, 'r') as f:
        tag_list = [line.strip() for line in f if line.strip()]

    word_tag_counts     = defaultdict(lambda: defaultdict(int))
    transition_counts   = defaultdict(lambda: defaultdict(int))
    tag_counts          = defaultdict(int)
    vocab               = set()

    with open(in_train_filename, 'r') as f:
        prev_tag = '*'
        for line in f:
            line = line.strip()

            if not line:
                transition_counts[prev_tag]['STOP'] += 1
                tag_counts[prev_tag] += 1
                prev_tag = '*'
                continue

            raw_word, tag = line.split('\t')
            word = normalise_token(raw_word)
            vocab.add(word)
            word_tag_counts[word][tag] += 1
            transition_counts[prev_tag][tag] += 1
            tag_counts[prev_tag] += 1
            prev_tag = tag

    vocab_size = len(vocab)
    tag_size = len(tag_list)

    with open(out_output_probs_filename, 'w') as f:
        for word in sorted(word_tag_counts.keys()):
            for tag in tag_list: 
                count = word_tag_counts[word].get(tag, 0)
                prob = (count + delta) / (tag_counts[tag] + delta *(vocab_size +1))
                f.write(f"{word}\t{tag}\t{prob:.6f}\n")
            
        for tag in tag_list:
            prob = delta / (tag_counts[tag] + delta * (vocab_size + 1))
            f.write(f"<UNK>\t{tag}\t{prob:.6f}\n")

    with open(out_trans_probs_filename, 'w') as f:
        all_tags = ['*'] + tag_list + ['STOP']
        for prev_tag in all_tags:
            if prev_tag == 'STOP':
                continue
            for curr_tag in all_tags:
                if curr_tag == '*':
                    continue
                count = transition_counts[prev_tag][curr_tag]
                prob = (count + delta) / (tag_counts[prev_tag] + delta * tag_size)
                f.write(f"{prev_tag}\t{curr_tag}\t{prob:.6f}\n")

output_probs2('./project_files/twitter_train.txt', './project_files/twitter_tags.txt', './project_files/output_probs2.txt', './project_files/trans_probs2.txt', delta=0.1)

def viterbi_predict2(in_tags_filename, in_trans_probs_filename, in_output_probs_filename, in_test_filename,
                     out_predictions_filename):
    
    with open(in_tags_filename, 'r') as f:
        tag_list = [line.strip() for line in f if line.strip()]

    transition_probs = defaultdict(dict)
    emission_probs = defaultdict(dict)

    with open(in_output_probs_filename, 'r') as f:
        for line in f:
            if line:
                word, tag, prob = line.strip().split('\t')
                emission_probs[word][tag] = float(prob)

    with open(in_trans_probs_filename, 'r') as f:
        for line in f:
            prev_tag, curr_tag, prob = line.strip().split('\t')
            transition_probs[prev_tag][curr_tag] = float(prob)

    def get_emission(word, tag): #helper function to get emission probability
        if word in emission_probs and tag in emission_probs[word]:
            return emission_probs[word][tag]
        return emission_probs["<UNK>"][tag]
        
    forced_tags = {
        "@USER" : "@",
        "URL" : "U",
        "NUMBER" : "$",
    }

    with open(in_test_filename, 'r') as f:
        lines = f.readlines()
        sentences = []
        sentence = []

        for line in lines:
            line = line.strip()
            if not line:
                if sentence:
                    sentences.append(sentence)
                    sentence = []
            else:
                sentence.append(line)
        if sentence:
            sentences.append(sentence)  

    with open(out_predictions_filename, 'w') as f:
        for raw_words in sentences:
            words = [normalise_token(word) for word in raw_words]
            n = len(words)
            v = [{} for _ in range(n)]
            backpointer = [{} for _ in range(n)]

            if words[0] in forced_tags:
                tag = forced_tags[words[0]]
                v[0][tag] = 1.0
                backpointer[0][tag] = '*'
            else:
                for tag in tag_list:
                    v[0][tag] = transition_probs['*'][tag] * get_emission(words[0], tag)
                    backpointer[0][tag] = '*'

            for t in range(1, n):
                if words[t] in forced_tags:
                    tag = forced_tags[words[t]]
                    best_prev = max(v[t-1], key=v[t-1].get, default='*')
                    v[t][tag] = 1.0
                    backpointer[t][tag] = best_prev
                    continue

                for curr_tag in tag_list:
                    max_prob = 0.0
                    best_prev = None
                    for prev_tag in tag_list:
                        prev_prob = v[t-1].get(prev_tag, 0.0)
                        trans_prob = transition_probs[prev_tag][curr_tag]
                        prob = prev_prob * trans_prob * get_emission(words[t], curr_tag)
                        if prob > max_prob:
                            max_prob = prob
                            best_prev = prev_tag
                    v[t][curr_tag] = max_prob
                    backpointer[t][curr_tag] = best_prev

            max_final_prob = 0.0
            best_final_tag = None
            for tag in v[-1]:
                prob = v[-1][tag] * transition_probs[tag]['STOP']
                if prob > max_final_prob:
                    max_final_prob = prob
                    best_final_tag = tag

            best_path = [best_final_tag]
            for t in range(n-1, 0, -1):
                best_path.insert(0, backpointer[t][best_path[0]])

            for tag in best_path:
                f.write(f"{tag}\n")
            f.write("\n")


def evaluate(in_prediction_filename, in_answer_filename):
    """Do not change this method"""
    with open(in_prediction_filename) as fin:
        predicted_tags = [l.strip() for l in fin.readlines() if len(l.strip()) != 0]

    with open(in_answer_filename) as fin:
        ground_truth_tags = [l.strip() for l in fin.readlines() if len(l.strip()) != 0]

    assert len(predicted_tags) == len(ground_truth_tags)
    correct = 0
    for pred, truth in zip(predicted_tags, ground_truth_tags):
        if pred == truth: correct += 1
    return correct, len(predicted_tags), correct/len(predicted_tags)



def run():
    '''
    You should not have to change the code in this method. We will use it to execute and evaluate your code.
    You can of course comment out the parts that are not relevant to the task that you are working on, but make sure to
    uncomment them later.
    This sequence of code corresponds to the sequence of questions in your project handout.
    '''

    ddir = './project_files' #your working dir

    in_train_filename = f'{ddir}/twitter_train.txt'

    naive_output_probs_filename = f'{ddir}/naive_output_probs.txt'

    in_test_filename = f'{ddir}/twitter_dev_no_tag.txt'
    in_ans_filename  = f'{ddir}/twitter_dev_ans.txt'
    naive_prediction_filename = f'{ddir}/naive_predictions.txt'
    naive_predict(naive_output_probs_filename, in_test_filename, naive_prediction_filename)
    correct, total, acc = evaluate(naive_prediction_filename, in_ans_filename)
    print(f'Naive prediction accuracy:     {correct}/{total} = {acc}')

    naive_prediction_filename2 = f'{ddir}/naive_predictions2.txt'
    naive_predict2(naive_output_probs_filename, in_train_filename, in_test_filename, naive_prediction_filename2)
    correct, total, acc = evaluate(naive_prediction_filename2, in_ans_filename)
    print(f'Naive prediction2 accuracy:    {correct}/{total} = {acc}')

    trans_probs_filename =  f'{ddir}/trans_probs.txt'
    output_probs_filename = f'{ddir}/output_probs.txt'

    in_tags_filename = f'{ddir}/twitter_tags.txt'
    viterbi_predictions_filename = f'{ddir}/viterbi_predictions.txt'

    viterbi_predict(in_tags_filename, trans_probs_filename, output_probs_filename, in_test_filename,
                    viterbi_predictions_filename)
    correct, total, acc = evaluate(viterbi_predictions_filename, in_ans_filename)
    print(f'Viterbi prediction accuracy:   {correct}/{total} = {acc}')

    trans_probs_filename2 =  f'{ddir}/trans_probs2.txt'
    output_probs_filename2 = f'{ddir}/output_probs2.txt'

    viterbi_predictions_filename2 = f'{ddir}/viterbi_predictions2.txt'
    viterbi_predict2(in_tags_filename, trans_probs_filename2, output_probs_filename2, in_test_filename,
                     viterbi_predictions_filename2)
    correct, total, acc = evaluate(viterbi_predictions_filename2, in_ans_filename)
    print(f'Viterbi2 prediction accuracy:  {correct}/{total} = {acc}')
    

if __name__ == '__main__':
    run()
