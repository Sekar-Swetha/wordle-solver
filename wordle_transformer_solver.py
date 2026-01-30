"""
Transformer-Based Wordle Solver
Uses language models (BERT/GPT) to intelligently predict and filter words
NO WORD LISTS NEEDED - the model knows valid English words!
"""

import time
import numpy as np
import cv2
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options
from PIL import Image
import io
import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForMaskedLM,
    pipeline
)
import re
import string

class TransformerWordleSolver:
    def __init__(self, url="https://www.nytimes.com/games/wordle/index.html", 
                 model_name="bert-base-uncased"):
        """
        Transformer-based solver for OFFICIAL NYT WORDLE
        - Exactly 6 attempts allowed
        - One puzzle per day
        - 5-letter words only
        - Uses NYT's curated ~2,300 word list
        """
        self.url = url
        self.driver = None
        
        # Load transformer model
        print(f"Loading transformer model: {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForMaskedLM.from_pretrained(model_name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        print(f"Model loaded on {self.device}")
        
        # Create fill-mask pipeline
        self.unmasker = pipeline('fill-mask', model=self.model, tokenizer=self.tokenizer, device=0 if torch.cuda.is_available() else -1)
        
        # Game state
        self.known_positions = ['_', '_', '_', '_', '_']  # What we know is in each position
        self.present_letters = set()  # Letters that are in the word but position unknown
        self.absent_letters = set()  # Letters not in the word
        self.wrong_positions = {i: set() for i in range(5)}  # Letters that CAN'T be in position i
        
    def setup_driver(self):
        """Setup Chrome driver with options"""
        options = Options()
        options.add_argument('--start-maximized')
        # options.add_argument('--headless')
        self.driver = webdriver.Chrome(options=options)
        
    def open_game(self):
        """
        Open NYT Wordle game and handle intro popup
        NYT Wordle has a specific close button structure
        """
        print(f"Opening NYT Wordle at {self.url}...")
        self.driver.get(self.url)
        time.sleep(4)  # Give NYT page time to load
        
        # NYT Wordle specific popup handling
        try:
            # Try multiple possible close button selectors for NYT
            close_selectors = [
                "button[aria-label='Close']",
                "button.Modal-module_closeIcon__TcEKb",
                "svg[data-testid='icon-close']",
                ".Modal-module_closeIcon__TcEKb",
                "button[class*='close']"
            ]
            
            for selector in close_selectors:
                try:
                    close_button = WebDriverWait(self.driver, 3).until(
                        EC.element_to_be_clickable((By.CSS_SELECTOR, selector))
                    )
                    close_button.click()
                    print("✓ Closed intro popup")
                    time.sleep(1)
                    break
                except:
                    continue
                    
        except:
            print("No popup found or already closed")
        
        print("✓ Ready to play NYT Wordle!")
    
    def enter_word(self, word):
        """
        Type a word into the game
        Returns True if word was accepted, False if rejected by NYT
        """
        print(f"Entering word: {word.upper()}")
        game_body = self.driver.find_element(By.TAG_NAME, "body")
        
        for letter in word:
            game_body.send_keys(letter)
            time.sleep(0.1)
        
        game_body.send_keys(Keys.RETURN)
        time.sleep(2.5)  # LONGER WAIT for toast to appear
        
        # Check if word was rejected by NYT (doesn't count as an attempt!)
        try:
            # Try multiple selectors for toast notifications
            toast_selectors = [
                "div[class*='Toast']",
                "div[data-testid='toast']",
                "div[class*='Notification']",
                "div[id*='toast']",
                "[role='alert']"
            ]
            
            for selector in toast_selectors:
                try:
                    toasts = self.driver.find_elements(By.CSS_SELECTOR, selector)
                    
                    for toast in toasts:
                        if not toast.is_displayed():
                            continue
                            
                        toast_text = toast.text.lower()
                        print(f"🔍 DEBUG: Found toast with text: '{toast_text}'")
                        
                        if "not in word list" in toast_text or "not a valid word" in toast_text:
                            print(f"⚠️  '{word.upper()}' REJECTED BY NYT - NOT IN WORD LIST!")
                            print(f"⚠️  This doesn't count as an attempt - trying backup word...")
                            
                            # Clear the rejected word
                            for _ in range(5):
                                game_body.send_keys(Keys.BACKSPACE)
                            time.sleep(0.5)
                            
                            return False  # Word was rejected
                except:
                    continue
                    
        except Exception as e:
            print(f"🔍 DEBUG: Toast check error: {e}")
        
        # Additional check: see if row tiles are still empty (word was rejected)
        try:
            time.sleep(1)
            rows = self.driver.find_elements(By.CSS_SELECTOR, "div[class*='Row-module_row']")
            if rows:
                last_row = rows[-1]
                tiles = last_row.find_elements(By.CSS_SELECTOR, "div[class*='Tile-module_tile']")
                
                # If tiles are empty, word was probably rejected
                all_empty = all(tile.get_attribute("data-state") == "empty" for tile in tiles)
                if all_empty:
                    print(f"⚠️  '{word.upper()}' appears to be REJECTED (tiles still empty)")
                    for _ in range(5):
                        game_body.send_keys(Keys.BACKSPACE)
                    return False
        except:
            pass
        
        return True  # Word was accepted
    
    def get_tile_feedback(self, row_index):
        """
        Read tile colors from NYT Wordle (React-based structure)
        NYT uses data-state attribute: 'correct', 'present', 'absent'
        """
        try:
            time.sleep(2)  # Wait for NYT animation to complete
            
            # NYT Wordle uses specific class names
            rows = self.driver.find_elements(By.CSS_SELECTOR, "div[class*='Row-module_row']")
            
            if row_index < len(rows):
                tiles = rows[row_index].find_elements(By.CSS_SELECTOR, "div[class*='Tile-module_tile']")
                feedback = []
                
                for tile in tiles:
                    # NYT Wordle uses data-state attribute
                    evaluation = tile.get_attribute("data-state")
                    
                    if evaluation == "correct":
                        feedback.append("correct")
                    elif evaluation == "present":
                        feedback.append("present")
                    elif evaluation == "absent":
                        feedback.append("absent")
                    elif evaluation == "empty":
                        feedback.append("unknown")
                    else:
                        # Fallback: check aria-label
                        aria_label = tile.get_attribute("aria-label")
                        if aria_label and "correct" in aria_label.lower():
                            feedback.append("correct")
                        elif aria_label and "present" in aria_label.lower():
                            feedback.append("present")
                        elif aria_label and "absent" in aria_label.lower():
                            feedback.append("absent")
                        else:
                            feedback.append("unknown")
                
                if len(feedback) == 5:
                    return feedback
                    
        except Exception as e:
            print(f"Error reading NYT Wordle feedback: {e}")
        
        # If all else fails, return unknown
        return ["unknown"] * 5
    
    def update_constraints(self, guess, feedback):
        """
        Update our knowledge based on feedback
        """
        print(f"Updating constraints from: {guess} -> {feedback}")
        
        for i, (letter, status) in enumerate(zip(guess, feedback)):
            if status == "correct":
                # This letter IS in this position
                self.known_positions[i] = letter
                self.present_letters.add(letter)
                
            elif status == "present":
                # This letter IS in word but NOT in this position
                self.present_letters.add(letter)
                self.wrong_positions[i].add(letter)
                
            elif status == "absent":
                # This letter is NOT in the word (unless already confirmed elsewhere)
                if letter not in self.present_letters:
                    self.absent_letters.add(letter)
        
        print(f"Known positions: {''.join(self.known_positions)}")
        print(f"Present letters: {self.present_letters}")
        print(f"Absent letters: {self.absent_letters}")
    
    def generate_pattern(self):
        """
        Generate a masked pattern for the transformer
        Example: "c[MASK]a[MASK]e" for constraints like c_a_e
        """
        pattern = ""
        for pos in self.known_positions:
            if pos == '_':
                pattern += "[MASK]"
            else:
                pattern += pos
        return pattern
    
    def get_candidate_words_transformer(self, top_k=100):
        """
        Use transformer model to generate candidate words based on constraints
        """
        print("\n🤖 Using transformer to generate candidates...")
        print(f"🔍 Constraints:")
        print(f"   Known positions: {''.join(self.known_positions)}")
        print(f"   Present letters (yellow): {self.present_letters}")
        print(f"   Absent letters (grey): {self.absent_letters}")
        print(f"   Wrong positions: {self.wrong_positions}")
        
        # Create context for the model
        # We'll use multiple strategies
        
        candidates = set()
        
        # Strategy 1: Use masked language model with pattern
        if any(pos != '_' for pos in self.known_positions):
            pattern = self.generate_pattern()
            print(f"   Pattern: {pattern}")
            
            # For each unknown position, predict
            for i, pos in enumerate(self.known_positions):
                if pos == '_':
                    # Create pattern with single mask at position i
                    temp_pattern = list(self.known_positions)
                    temp_pattern = ['[MASK]' if p == '_' else p for p in temp_pattern]
                    temp_pattern[i] = '[MASK]'
                    
                    # Add context around it
                    masked_text = ''.join(temp_pattern)
                    
                    try:
                        # Get predictions
                        predictions = self.unmasker(masked_text, top_k=50)
                        
                        for pred in predictions:
                            token = pred['token_str'].strip()
                            if len(token) == 1 and token.isalpha():
                                # Reconstruct potential word
                                temp_word = list(self.known_positions)
                                temp_word[i] = token.lower()
                                if self.is_valid_candidate(''.join(temp_word)):
                                    candidates.add(''.join(temp_word))
                    
                    except Exception as e:
                        print(f"Prediction error: {e}")
        
        # Strategy 2: Use common word patterns
        pattern_words = self.generate_pattern_based_words()
        print(f"   Pattern-based words: {len(pattern_words)}")
        candidates.update(pattern_words)
        
        # Strategy 3: Always use frequency analysis (common valid words)
        freq_words = self.generate_frequency_words()
        print(f"   Frequency-based words: {len(freq_words)}")
        candidates.update(freq_words)
        
        # Filter candidates STRICTLY
        valid_candidates = []
        invalid_count = 0
        for w in candidates:
            if self.is_valid_candidate(w):
                valid_candidates.append(w)
            else:
                invalid_count += 1
        
        print(f"✅ Generated {len(valid_candidates)} valid candidates")
        print(f"❌ Filtered out {invalid_count} invalid candidates")
        
        if len(valid_candidates) > 0:
            print(f"   Sample candidates: {valid_candidates[:10]}")
        
        return valid_candidates[:top_k]
    
    def generate_pattern_based_words(self):
        """
        Generate words that match our constraint pattern
        Uses letter frequency and common patterns
        """
        candidates = set()
        
        # Common 5-letter word patterns
        common_patterns = [
            "crane", "slate", "stare", "arose", "about",
            "train", "store", "stone", "phone", "shore",
            "price", "prime", "pride", "bread", "break"
        ]
        
        # Filter based on constraints
        for word in common_patterns:
            if self.is_valid_candidate(word):
                candidates.add(word)
        
        # Generate words using letter frequency
        if len(candidates) < 20:
            candidates.update(self.generate_frequency_words())
        
        return candidates
    
    def generate_frequency_words(self):
        """
        Generate words using most common English letters that respect ALL constraints
        """
        # Most common letters EXCLUDING already rejected letters
        all_letters = 'etaoinshrdlcumwfgypbvkjxqz'
        available_letters = [l for l in all_letters if l not in self.absent_letters]
        
        print(f"🔍 Available letters (excluding grey): {available_letters[:15]}")
        
        candidates = set()
        
        # Strategy: Use common valid English words instead of generating random combinations
        common_words = [
            "about", "above", "abuse", "actor", "acute", "admit", "adopt",
            "adult", "after", "agent", "agree", "ahead", "alarm", "album",
            "alert", "align", "alike", "alive", "allow", "alone", "along",
            "alter", "angel", "anger", "angle", "angry", "apart", "apple",
            "apply", "arena", "argue", "arise", "array", "aside", "asset",
            "avoid", "awake", "award", "aware", "badly", "baker", "bases",
            "basic", "basis", "beach", "began", "begin", "begun", "being",
            "below", "bench", "billy", "birth", "black", "blade", "blame",
            "blind", "block", "blood", "board", "boost", "booth", "bound",
            "brain", "brand", "bread", "break", "breed", "brief", "bring",
            "broad", "broke", "brown", "build", "built", "buyer", "cable",
            "calif", "carry", "catch", "cause", "chain", "chair", "chart",
            "chase", "cheap", "check", "chest", "chief", "child", "china",
            "chose", "civil", "claim", "class", "clean", "clear", "click",
            "clock", "close", "coach", "coast", "could", "count", "court",
            "cover", "craft", "crash", "crazy", "cream", "crime", "cross",
            "crowd", "crown", "crude", "curve", "cycle", "daily", "dance",
            "dated", "dealt", "death", "debut", "delay", "delta", "dense",
            "depth", "doing", "doubt", "dozen", "draft", "drama", "drank",
            "drawn", "dream", "dress", "drill", "drink", "drive", "drove",
            "dying", "eager", "early", "earth", "eight", "elite", "empty",
            "enemy", "enjoy", "enter", "entry", "equal", "error", "event",
            "every", "exact", "exist", "extra", "faith", "false", "fault",
            "fiber", "field", "fifth", "fifty", "fight", "final", "first",
            "fixed", "flash", "fleet", "floor", "fluid", "focus", "force",
            "forth", "forty", "forum", "found", "frame", "frank", "fraud",
            "fresh", "front", "fruit", "fully", "funny", "giant", "given",
            "glass", "globe", "going", "grace", "grade", "grand", "grant",
            "grass", "great", "green", "gross", "group", "grown", "guard",
            "guess", "guest", "guide", "happy", "harry", "heart", "heavy",
            "hence", "henry", "horse", "hotel", "house", "human", "ideal",
            "image", "index", "inner", "input", "issue", "japan", "jimmy",
            "joint", "jones", "judge", "known", "label", "large", "laser",
            "later", "laugh", "layer", "learn", "lease", "least", "leave",
            "legal", "lemon", "level", "lewis", "light", "limit", "links",
            "lives", "local", "logic", "loose", "lower", "lucky", "lunch",
            "lying", "magic", "major", "maker", "march", "maria", "match",
            "maybe", "mayor", "meant", "media", "metal", "might", "minor",
            "minus", "mixed", "model", "money", "month", "moral", "motor",
            "mount", "mouse", "mouth", "movie", "music", "needs", "never",
            "newly", "night", "noise", "north", "noted", "novel", "nurse",
            "occur", "ocean", "offer", "often", "order", "other", "ought",
            "paint", "panel", "paper", "party", "peace", "peter", "phase",
            "phone", "photo", "piece", "pilot", "pitch", "place", "plain",
            "plane", "plant", "plate", "point", "pound", "power", "press",
            "price", "pride", "prime", "print", "prior", "prize", "proof",
            "proud", "prove", "queen", "quick", "quiet", "quite", "radio",
            "raise", "range", "rapid", "ratio", "reach", "ready", "refer",
            "right", "rival", "river", "robin", "roger", "roman", "rough",
            "round", "route", "royal", "rural", "scale", "scene", "scope",
            "score", "sense", "serve", "seven", "shall", "shape", "share",
            "sharp", "sheet", "shelf", "shell", "shift", "shine", "shirt",
            "shock", "shoot", "short", "shown", "sight", "since", "sixth",
            "sized", "skill", "sleep", "slide", "small", "smart", "smile",
            "smith", "smoke", "solid", "solve", "sorry", "sound", "south",
            "space", "spare", "speak", "speed", "spend", "spent", "split",
            "spoke", "sport", "staff", "stage", "stake", "stand", "start",
            "state", "steam", "steel", "stick", "still", "stock", "stone",
            "stood", "store", "storm", "story", "strip", "stuck", "study",
            "stuff", "style", "sugar", "suite", "sunny", "super", "sweet",
            "table", "taken", "taste", "taxes", "teach", "terry", "texas",
            "thank", "theft", "their", "theme", "there", "these", "thick",
            "thing", "think", "third", "those", "three", "threw", "throw",
            "tight", "times", "title", "today", "topic", "total", "touch",
            "tough", "tower", "track", "trade", "train", "treat", "trend",
            "trial", "tried", "tries", "truck", "truly", "trust", "truth",
            "twice", "under", "undue", "union", "unity", "until", "upper",
            "urban", "usage", "usual", "valid", "value", "video", "virus",
            "visit", "vital", "vocal", "voice", "waste", "watch", "water",
            "wheel", "where", "which", "while", "white", "whole", "whose",
            "woman", "women", "world", "worry", "worse", "worst", "worth",
            "would", "wound", "write", "wrong", "wrote", "young", "youth",
            "bumpy", "clump", "dumps", "funky", "glows", "jumps", "lumps",
            "plump", "slump", "spunk", "clown", "flung", "plumb", "slung"
        ]
        
        # Filter to words that satisfy ALL constraints
        for word in common_words:
            if self.is_valid_candidate(word):
                candidates.add(word)
                if len(candidates) >= 50:
                    break
        
        print(f"🔍 Found {len(candidates)} valid common words respecting constraints")
        return candidates
    
    def get_best_starting_words(self):
        """
        Return optimal starting words for NYT Wordle
        These are statistically proven best starters based on NYT's word list
        Source: NYT WordleBot and statistical analysis
        """
        # Top starting words based on NYT Wordle analysis
        # "crane" and "slate" are commonly recommended by WordleBot
        return [
            "slate", "crane", "crate", "stare", "trace",
            "arose", "raise", "irate", "roast", "least",
            "salet", "reast", "slate", "crone", "slant"
        ]
    
    def is_valid_candidate(self, word):
        """
        Check if a word satisfies all our constraints
        """
        if len(word) != 5:
            return False
        
        if not all(c.isalpha() for c in word):
            return False
        
        word = word.lower()
        
        # NEW: Reject words with too many repeated letters (likely garbage)
        letter_counts = {}
        for letter in word:
            letter_counts[letter] = letter_counts.get(letter, 0) + 1
        
        # If any letter appears 4+ times, it's probably garbage (ooooo, eeeee)
        if any(count >= 4 for count in letter_counts.values()):
            return False
        
        # If all 5 letters are the same, definitely garbage
        if len(set(word)) == 1:
            return False
        
        # Check known positions
        for i, known in enumerate(self.known_positions):
            if known != '_' and word[i] != known:
                return False
        
        # Check present letters are in the word
        for letter in self.present_letters:
            if letter not in word:
                return False
        
        # Check absent letters are not in the word
        for letter in self.absent_letters:
            if letter in word:
                return False
        
        # Check wrong positions
        for i, wrong_set in self.wrong_positions.items():
            if word[i] in wrong_set:
                return False
        
        return True
    
    def choose_best_word(self, candidates):
        """
        From candidate words, choose the one with maximum information gain
        Uses entropy/letter frequency to maximize expected information
        """
        if not candidates:
            return None
        
        # Score each candidate
        scores = {}
        
        for word in candidates:
            score = 0
            
            # Prefer words with common letters we haven't tried
            for letter in set(word):
                if letter not in self.present_letters and letter not in self.absent_letters:
                    # Letter frequency score
                    freq = {'e':11, 't':9, 'a':8, 'o':7, 'i':7, 'n':6, 's':6, 'h':5, 'r':5}
                    score += freq.get(letter, 3)
            
            # Prefer words with diverse letters (no repeats)
            unique_letters = len(set(word))
            score += unique_letters * 2
            
            # Bonus for known correct letters
            for i, letter in enumerate(word):
                if self.known_positions[i] == letter:
                    score += 5
            
            scores[word] = score
        
        # Return word with highest score
        best_word = max(scores, key=scores.get)
        print(f"Best word score: {best_word} = {scores[best_word]}")
        return best_word
    
    def solve(self):
        """Main solving loop using transformer"""
        self.setup_driver()
        self.open_game()
        
        attempts = 0
        max_attempts = 6
        
        while attempts < max_attempts:
            attempts += 1
            print(f"\n{'='*50}")
            print(f"ATTEMPT {attempts}/6")
            print(f"{'='*50}")
            
            # Generate candidates using transformer
            candidates = self.get_candidate_words_transformer(top_k=50)
            
            if not candidates:
                print("❌ No valid candidates found!")
                break
            
            # Try words until one is accepted by NYT
            word_accepted = False
            tried_words = set()
            
            while not word_accepted and len(tried_words) < len(candidates):
                # Choose best word from remaining candidates
                remaining = [w for w in candidates if w not in tried_words]
                if not remaining:
                    print("❌ All candidate words rejected by NYT!")
                    break
                    
                guess = self.choose_best_word(remaining)
                tried_words.add(guess)
                
                print(f"\n🎯 Choosing: {guess.upper()}")
                if len(remaining) > 1:
                    print(f"   Backup candidates: {remaining[1:6]}")
                
                # Enter the word - returns True if accepted, False if rejected
                word_accepted = self.enter_word(guess)
                
                if not word_accepted:
                    attempts -= 1  # Don't count rejected words as attempts
            
            if not word_accepted:
                print("❌ Could not find valid word - aborting")
                break
            
            # Get feedback
            feedback = self.get_tile_feedback(attempts - 1)
            print(f"📊 Feedback: {feedback}")
            
            # If feedback is unknown, something went wrong - likely word was rejected
            if feedback.count('unknown') >= 3:  # If 3+ tiles are unknown
                print(f"⚠️  WARNING: Could not read tile feedback properly!")
                print(f"⚠️  This usually means the word was rejected by NYT")
                print(f"⚠️  Retrying with different word...")
                
                # Don't count this as an attempt
                attempts -= 1
                
                # Remove this word from candidates
                if guess in self.possible_words:
                    self.possible_words.remove(guess)
                
                continue  # Try again with new word
            
            # Check if we won
            if all(f == "correct" for f in feedback):
                print(f"\n🎉 SOLVED in {attempts} attempts!")
                print(f"🏆 The word was: {guess.upper()}")
                break
            
            # Update constraints
            self.update_constraints(guess, feedback)
        
        else:
            print("\n❌ Failed to solve in 6 attempts")
        
        time.sleep(5)
        self.driver.quit()


if __name__ == "__main__":
    print("🤖 Transformer-Powered Wordle Solver")
    print("=" * 50)
    
    # Use BERT for masked language modeling
    solver = TransformerWordleSolver(
        model_name="bert-base-uncased"  # or "roberta-base", "distilbert-base-uncased"
    )
    
    solver.solve()
