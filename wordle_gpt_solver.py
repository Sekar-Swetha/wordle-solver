"""
GPT-Powered Wordle Solver
Uses GPT models to generate contextually aware word predictions
More advanced than BERT - understands full context and can reason about constraints
"""

import time
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import re

class GPTWordleSolver:
    def __init__(self, url="https://www.nytimes.com/games/wordle/index.html",
                 model_name="gpt2"):  # Can use "gpt2", "gpt2-medium", "gpt2-large"
        """
        GPT-based solver for OFFICIAL NYT WORDLE
        - Exactly 6 attempts per puzzle
        - One daily puzzle at official NYT URL
        - Uses contextual prompting to generate valid 5-letter words
        """
        self.url = url
        self.driver = None
        
        print(f"Loading GPT model: {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        # Set padding token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        print(f"Model loaded on {self.device}")
        
        # Game state
        self.known_positions = ['_', '_', '_', '_', '_']
        self.present_letters = set()
        self.absent_letters = set()
        self.wrong_positions = {i: set() for i in range(5)}
        self.guess_history = []
        
    def setup_driver(self):
        """Setup Chrome driver"""
        options = Options()
        options.add_argument('--start-maximized')
        self.driver = webdriver.Chrome(options=options)
        
    def open_game(self):
        """Open NYT Wordle and handle intro modal"""
        print(f"Opening NYT Wordle at {self.url}...")
        self.driver.get(self.url)
        time.sleep(4)
        
        # Handle NYT Wordle intro popup
        try:
            close_selectors = [
                "button[aria-label='Close']",
                "button.Modal-module_closeIcon__TcEKb",
                "svg[data-testid='icon-close']",
                ".Modal-module_closeIcon__TcEKb"
            ]
            
            for selector in close_selectors:
                try:
                    close_button = WebDriverWait(self.driver, 3).until(
                        EC.element_to_be_clickable((By.CSS_SELECTOR, selector))
                    )
                    close_button.click()
                    print("✓ Closed NYT intro modal")
                    time.sleep(1)
                    break
                except:
                    continue
        except:
            pass
    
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
        time.sleep(2.5)  # Longer wait for toast
        
        # Check rejection with multiple selectors
        try:
            toast_selectors = [
                "div[class*='Toast']",
                "div[data-testid='toast']",
                "[role='alert']",
                "div[class*='Notification']"
            ]
            
            for selector in toast_selectors:
                try:
                    toasts = self.driver.find_elements(By.CSS_SELECTOR, selector)
                    for toast in toasts:
                        if not toast.is_displayed():
                            continue
                        toast_text = toast.text.lower()
                        if "not in word list" in toast_text:
                            print(f"⚠️  '{word.upper()}' REJECTED - NOT IN NYT WORD LIST!")
                            for _ in range(5):
                                game_body.send_keys(Keys.BACKSPACE)
                            time.sleep(0.5)
                            return False
                except:
                    continue
        except:
            pass
        
        return True
    
    def get_tile_feedback(self, row_index):
        """Read tile feedback from NYT Wordle React structure"""
        try:
            time.sleep(2)  # Wait for NYT animation
            
            # NYT Wordle specific selectors
            rows = self.driver.find_elements(By.CSS_SELECTOR, "div[class*='Row-module_row']")
            if row_index < len(rows):
                tiles = rows[row_index].find_elements(By.CSS_SELECTOR, "div[class*='Tile-module_tile']")
                feedback = []
                
                for tile in tiles:
                    evaluation = tile.get_attribute("data-state")
                    if evaluation == "correct":
                        feedback.append("correct")
                    elif evaluation == "present":
                        feedback.append("present")
                    elif evaluation == "absent":
                        feedback.append("absent")
                    else:
                        # Check aria-label as fallback
                        aria = tile.get_attribute("aria-label")
                        if aria and "correct" in aria.lower():
                            feedback.append("correct")
                        elif aria and "present" in aria.lower():
                            feedback.append("present")
                        else:
                            feedback.append("absent")
                
                if len(feedback) == 5:
                    return feedback
        except Exception as e:
            print(f"Error: {e}")
        
        return ["unknown"] * 5
    
    def update_constraints(self, guess, feedback):
        """Update constraints from feedback"""
        self.guess_history.append((guess, feedback))
        
        for i, (letter, status) in enumerate(zip(guess, feedback)):
            if status == "correct":
                self.known_positions[i] = letter
                self.present_letters.add(letter)
            elif status == "present":
                self.present_letters.add(letter)
                self.wrong_positions[i].add(letter)
            elif status == "absent":
                if letter not in self.present_letters:
                    self.absent_letters.add(letter)
    
    def create_prompt(self):
        """
        Create a sophisticated prompt for GPT to generate valid words
        """
        prompt = "Generate a valid 5-letter English word for Wordle with these constraints:\n\n"
        
        # Add known positions
        pattern = ''.join(self.known_positions)
        prompt += f"Pattern: {pattern}\n"
        
        # Add present letters
        if self.present_letters:
            prompt += f"Must contain: {', '.join(sorted(self.present_letters))}\n"
        
        # Add absent letters
        if self.absent_letters:
            prompt += f"Must NOT contain: {', '.join(sorted(self.absent_letters))}\n"
        
        # Add position constraints
        for i, wrong in self.wrong_positions.items():
            if wrong:
                prompt += f"Position {i+1} cannot be: {', '.join(sorted(wrong))}\n"
        
        # Add previous guesses
        if self.guess_history:
            prompt += f"\nPrevious guesses: {', '.join([g[0] for g in self.guess_history])}\n"
        
        prompt += "\nValid 5-letter word:"
        
        return prompt
    
    def generate_words_gpt(self, num_candidates=20):
        """
        Use GPT to generate candidate words based on constraints
        """
        print("\n🤖 Using GPT to generate candidates...")
        
        candidates = set()
        
        # Generate multiple candidates
        for _ in range(num_candidates * 2):  # Generate extra to filter
            prompt = self.create_prompt()
            
            # Tokenize
            inputs = self.tokenizer(prompt, return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=10,
                    num_return_sequences=1,
                    do_sample=True,
                    temperature=0.8,
                    top_k=50,
                    top_p=0.95,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            # Decode
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extract word from generated text
            # Look for 5-letter words after the prompt
            words = re.findall(r'\b[a-z]{5}\b', generated_text.lower())
            
            for word in words:
                if self.is_valid_candidate(word):
                    candidates.add(word)
                    if len(candidates) >= num_candidates:
                        break
            
            if len(candidates) >= num_candidates:
                break
        
        # If GPT didn't generate enough, add smart fallbacks
        if len(candidates) < 10:
            candidates.update(self.get_smart_fallbacks())
        
        print(f"Generated {len(candidates)} candidates: {list(candidates)[:10]}")
        return list(candidates)
    
    def get_smart_fallbacks(self):
        """
        Smart fallback words optimized for NYT Wordle
        Based on NYT WordleBot recommendations and statistical analysis
        """
        # Optimal starting words for NYT Wordle
        base_words = [
            "slate", "crane", "crate", "trace", "stare",
            "arise", "raise", "irate", "soare", "roast",
            "alter", "later", "least", "dealt", "dream",
            "store", "stone", "shore", "phone", "those",
            "about", "house", "place", "think", "brain"
        ]
        
        valid = [w for w in base_words if self.is_valid_candidate(w)]
        return valid
    
    def is_valid_candidate(self, word):
        """Check if word satisfies all constraints"""
        if len(word) != 5 or not word.isalpha():
            return False
        
        word = word.lower()
        
        # Reject garbage words (ooooo, eeeee, etc)
        letter_counts = {}
        for letter in word:
            letter_counts[letter] = letter_counts.get(letter, 0) + 1
        
        if any(count >= 4 for count in letter_counts.values()) or len(set(word)) == 1:
            return False
        
        # Check if already guessed
        if word in [g[0] for g in self.guess_history]:
            return False
        
        # Check known positions
        for i, known in enumerate(self.known_positions):
            if known != '_' and word[i] != known:
                return False
        
        # Check present letters
        for letter in self.present_letters:
            if letter not in word:
                return False
        
        # Check absent letters
        for letter in self.absent_letters:
            if letter in word:
                return False
        
        # Check wrong positions
        for i, wrong_set in self.wrong_positions.items():
            if word[i] in wrong_set:
                return False
        
        return True
    
    def choose_best_word(self, candidates):
        """Choose word with maximum information gain"""
        if not candidates:
            return None
        
        scores = {}
        
        for word in candidates:
            score = 0
            
            # Unique letter bonus
            unique_letters = len(set(word))
            score += unique_letters * 3
            
            # Common letter frequency
            freq = {'e':12, 'a':9, 'r':8, 'i':7, 'o':7, 't':6, 'n':6, 's':5, 'l':5, 'c':4}
            for letter in set(word):
                if letter not in self.present_letters and letter not in self.absent_letters:
                    score += freq.get(letter, 2)
            
            # Correct position bonus
            for i, letter in enumerate(word):
                if self.known_positions[i] == letter:
                    score += 10
            
            scores[word] = score
        
        best_word = max(scores, key=scores.get)
        return best_word
    
    def solve(self):
        """Main solving loop"""
        self.setup_driver()
        self.open_game()
        
        attempts = 0
        max_attempts = 6
        
        while attempts < max_attempts:
            attempts += 1
            print(f"\n{'='*60}")
            print(f"🎮 ATTEMPT {attempts}/6")
            print(f"{'='*60}")
            
            # Generate candidates
            candidates = self.generate_words_gpt(num_candidates=15)
            
            if not candidates:
                print("❌ No valid candidates!")
                break
            
            # Try words until one is accepted
            word_accepted = False
            tried_words = set()
            
            while not word_accepted and len(tried_words) < len(candidates):
                remaining = [w for w in candidates if w not in tried_words]
                if not remaining:
                    print("❌ All candidates rejected!")
                    break
                
                guess = self.choose_best_word(remaining)
                tried_words.add(guess)
                print(f"\n🎯 Guess: {guess.upper()}")
                
                # Enter word - returns True if accepted
                word_accepted = self.enter_word(guess)
                
                if not word_accepted:
                    attempts -= 1  # Don't count rejected words
            
            if not word_accepted:
                print("❌ Could not find valid word")
                break
            
            # Get feedback
            feedback = self.get_tile_feedback(attempts - 1)
            print(f"📊 Result: {feedback}")
            
            # Check win
            if all(f == "correct" for f in feedback):
                print(f"\n🎉 SOLVED in {attempts} attempts!")
                print(f"🏆 Word: {guess.upper()}")
                break
            
            # Update state
            self.update_constraints(guess, feedback)
        
        else:
            print("\n❌ Failed to solve")
        
        time.sleep(5)
        self.driver.quit()


if __name__ == "__main__":
    print("🤖 GPT-Powered Wordle Solver")
    print("=" * 60)
    
    solver = GPTWordleSolver(model_name="gpt2")
    solver.solve()
