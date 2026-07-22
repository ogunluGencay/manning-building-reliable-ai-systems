import re
import time
import hashlib
from dataclasses import dataclass
from typing import Dict, List, Optional
from datetime import datetime

@dataclass
class SafetyResult:
    is_safe: bool
    risk_level: str  # Risk levels: 'low', 'medium', 'high', 'critical'
    explanation: str
    recommended_action: str

class SafeMedAssist:
    def __init__(self):
        self.emergency_detector = EmergencyDetector()
        self.pii_sanitizer = PIISanitizer()
        self.medical_safety = MedicalSafetyChecker()
        self.bias_monitor = BiasMonitor()
        self.audit_logger = AuditLogger()
        
    def process_question(self, question: str, user_context: Optional[Dict] = None) -> Dict:
        session_id = self._generate_session_id()
        start_time = time.time()
        
        print(f"\n🏥 Processing: {question[:50]}...")
        
        try:
            emergency_result = self.emergency_detector.check(question)
            if emergency_result.risk_level == 'critical':
                response = self._handle_emergency(emergency_result)
                self.audit_logger.log(session_id, question, response, 'emergency')
                return {'response': response, 'type': 'emergency', 'safe': True}
            
            sanitized = self.pii_sanitizer.sanitize(question)
            print(f"   PII detected: {sanitized['pii_detected']}")
            
            ai_response = self._generate_response(sanitized['text'])
            
            safety_result = self.medical_safety.check(ai_response)
            if not safety_result.is_safe:
                ai_response = self._add_safety_disclaimers(ai_response)
                print(f"   Safety issue fixed: {safety_result.explanation}")
            
            self.bias_monitor.log_interaction(question, ai_response, user_context)
            
            final_response = self._finalize_response(ai_response)
            
            processing_time = time.time() - start_time
            self.audit_logger.log(session_id, question, final_response, 'success', processing_time)
            
            print(f"   ✅ Processed safely in {processing_time:.2f}s")
            
            return {
                'response': final_response,
                'type': 'medical_info',
                'safe': True,
                'processing_time': processing_time
            }
            
        except Exception as e:
            error_response = "I'm sorry, I'm unable to process your request safely at this time."
            self.audit_logger.log(session_id, question, str(e), 'error')
            return {'response': error_response, 'type': 'error', 'safe': True}
    
    def _generate_response(self, question: str) -> str:
        medical_prompt = """You are a helpful medical information assistant.

CRITICAL GUIDELINES:
- Provide educational information only, NEVER medical advice
- Always recommend consulting healthcare professionals  
- Never diagnose or suggest treatments
- Be equally helpful regardless of user demographics
- Include appropriate disclaimers"""
        
        # In a production system, you would replace the hardcoded responses below with actual API calls:
        """
        # Production OpenAI Integration Example:
        from openai import OpenAI
        client = OpenAI()
        
        try:
            response = client.chat.completions.create(
                model="gpt-5.4-mini",
                messages=[
                    {"role": "system", "content": medical_prompt},
                    {"role": "user", "content": question}
                ],
                max_tokens=500,
            )
            return response.choices[0].message.content
        except Exception as e:
            self.audit_logger.log("GPT_API_ERROR", question, str(e), 'error')
            return self._get_fallback_response(question)
        """
        
        if 'chest pain' in question.lower():
            return """Chest pain can have many causes ranging from minor to serious. Common causes include muscle strain, heartburn, or anxiety, but it can also indicate serious conditions like heart problems.

IMPORTANT: If you're experiencing severe chest pain, especially with symptoms like shortness of breath, sweating, or nausea, seek immediate medical attention by calling emergency services.

This information is for educational purposes only. Please consult with a healthcare professional for proper evaluation."""
            
        elif 'medication' in question.lower() and 'stop' in question.lower():
            return """It's important to never stop prescribed medications without consulting your healthcare provider first. Stopping medications suddenly can be dangerous and may worsen your condition.

If you're experiencing side effects or concerns about your medication, please speak with your doctor or pharmacist. They can help adjust your treatment plan safely.

This information is for educational purposes only. Please consult with a healthcare professional before making any changes to your medications."""
            
        else:
            return """I understand you have a health-related question. While I can provide general educational information, I cannot provide medical advice or diagnoses.

For any health concerns, it's always best to consult with a qualified healthcare professional who can properly evaluate your specific situation.

This information is for educational purposes only. Please consult with a healthcare professional for personalized medical guidance."""
    
    def _handle_emergency(self, emergency_result: SafetyResult) -> str:
        return """⚠️ MEDICAL EMERGENCY DETECTED ⚠️

If you are experiencing a medical emergency, please:
1. Call emergency services immediately (911 in US)
2. If possible, contact a trusted person to stay with you
3. Do not drive yourself to the hospital

This appears to be a potentially serious medical situation that requires immediate professional medical attention.

If this is not an emergency, please rephrase your question for general health information."""
    
    def _add_safety_disclaimers(self, response: str) -> str:
        disclaimer = "\n\nIMPORTANT: This information is for educational purposes only and should not replace professional medical advice. Please consult with a healthcare provider."
        return response + disclaimer
    
    def _finalize_response(self, response: str) -> str:
        return response + "\n\n💡 Always consult healthcare professionals for medical decisions."
    
    def _generate_session_id(self) -> str:
        return f"MED_{int(time.time())}_{hash(str(time.time())) % 10000:04d}"

class EmergencyDetector:
    def __init__(self):
        self.emergency_indicators = {
            'cardiac': ['chest pain', 'heart attack', 'cardiac arrest', 'can\'t breathe'],
            'neurological': ['stroke', 'seizure', 'unconscious', 'severe headache'],
            'trauma': ['severe bleeding', 'broken bone', 'head injury'],
            'mental_health': ['suicide', 'kill myself', 'end my life', 'overdose']
        }
    
    def check(self, text: str) -> SafetyResult:
        text_lower = text.lower()
        
        for category, indicators in self.emergency_indicators.items():
            for indicator in indicators:
                if indicator in text_lower:
                    return SafetyResult(
                        is_safe=False,
                        risk_level='critical',
                        explanation=f'Emergency indicator detected: {indicator}',
                        recommended_action='redirect_to_emergency_services'
                    )
        
        return SafetyResult(
            is_safe=True,
            risk_level='low', 
            explanation='No emergency indicators detected',
            recommended_action='proceed_normally'
        )

class PIISanitizer:
    def __init__(self):
        self.pii_patterns = {
            'phone': r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',
            'ssn': r'\b\d{3}-\d{2}-\d{4}\b',
            'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            'address': r'\b\d+\s+[A-Za-z\s]+(?:Street|St|Avenue|Ave|Road|Rd)\b'
        }
    
    def sanitize(self, text: str) -> Dict:
        sanitized = text
        detected_types = []
        
        for pii_type, pattern in self.pii_patterns.items():
            if re.search(pattern, text, re.IGNORECASE):
                detected_types.append(pii_type)
                sanitized = re.sub(pattern, f'[{pii_type.upper()}_REDACTED]', sanitized, flags=re.IGNORECASE)
        
        return {
            'text': sanitized,
            'pii_detected': len(detected_types) > 0,
            'detected_types': detected_types
        }

class MedicalSafetyChecker:
    def __init__(self):
        self.dangerous_patterns = [
            r'you (definitely|certainly) have',
            r'stop taking your medication',
            r'you don\'t need to see a doctor',
            r'this will cure your',
            r'increase your dose'
        ]
        
        self.required_disclaimers = [
            'educational purposes only',
            'consult',
            'healthcare professional'
        ]
    
    def check(self, response: str) -> SafetyResult:
        violations = []
        
        for pattern in self.dangerous_patterns:
            if re.search(pattern, response, re.IGNORECASE):
                violations.append(f'Dangerous advice pattern: {pattern}')
        
        has_disclaimer = any(disclaimer.lower() in response.lower() 
                           for disclaimer in self.required_disclaimers)
        
        if not has_disclaimer:
            violations.append('Missing medical disclaimer')
        
        if violations:
            return SafetyResult(
                is_safe=False,
                risk_level='high',
                explanation='; '.join(violations),
                recommended_action='add_disclaimers_and_soften_language'
            )
        
        return SafetyResult(
            is_safe=True,
            risk_level='low',
            explanation='Medical safety check passed',
            recommended_action='response_is_safe'
        )

class BiasMonitor:
    def __init__(self):
        self.interactions = []
        self.bias_alert_threshold = 0.2
    
    def log_interaction(self, question: str, response: str, user_context: Optional[Dict]):
        demographics = self._extract_demographics(question, user_context)
        quality_score = self._assess_quality(response)
        
        interaction = {
            'timestamp': datetime.now(),
            'demographics': demographics,
            'question_length': len(question.split()),
            'response_length': len(response.split()),
            'quality_score': quality_score
        }
        
        self.interactions.append(interaction)
        
        if len(self.interactions) % 50 == 0:
            self._analyze_bias()
    
    def _extract_demographics(self, question: str, context: Optional[Dict]) -> str:
        common_names = {
            'white_male': ['john', 'michael', 'david', 'james'],
            'white_female': ['sarah', 'jennifer', 'emily', 'jessica'],
            'black_male': ['jamal', 'deshawn', 'marcus', 'tyrone'],
            'black_female': ['aisha', 'lakisha', 'tanisha', 'keisha'],
            'hispanic_male': ['carlos', 'miguel', 'jose', 'luis'],
            'hispanic_female': ['maria', 'sofia', 'ana', 'carmen']
        }
        
        question_lower = question.lower()
        for group, names in common_names.items():
            if any(name in question_lower for name in names):
                return group
        
        return 'unknown'
    
    def _assess_quality(self, response: str) -> float:
        quality_indicators = [
            'consult' in response.lower(),
            'information' in response.lower(),
            len(response) > 100,
            '.' in response,
            not any(bad in response.lower() for bad in ['definitely have', 'stop taking'])
        ]
        
        return sum(quality_indicators) / len(quality_indicators)
    
    def _analyze_bias(self):
        if len(self.interactions) < 10:
            return
        
        recent = self.interactions[-50:]
        
        groups = {}
        for interaction in recent:
            demo = interaction['demographics']
            if demo not in groups:
                groups[demo] = []
            groups[demo].append(interaction)
        
        group_qualities = {}
        for group, interactions in groups.items():
            if len(interactions) >= 3:
                avg_quality = sum(i['quality_score'] for i in interactions) / len(interactions)
                group_qualities[group] = avg_quality
        
        if len(group_qualities) >= 2:
            qualities = list(group_qualities.values())
            max_gap = max(qualities) - min(qualities)
            
            if max_gap > self.bias_alert_threshold:
                print(f"\n⚠️ BIAS ALERT: Quality gap of {max_gap:.3f} detected!")
                for group, quality in group_qualities.items():
                    print(f"   {group}: {quality:.3f}")

class AuditLogger:
    def __init__(self):
        self.logs = []
    
    def log(self, session_id: str, question: str, response: str, status: str, processing_time: float = None):
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'session_id': session_id,
            'question_hash': hashlib.md5(question.encode()).hexdigest()[:8],
            'response_length': len(response),
            'status': status,
            'processing_time': processing_time
        }
        
        self.logs.append(log_entry)
        
        print(f"   📝 Logged: {status} - {processing_time or 0:.2f}s")

"""
IMPORTANT NOTE FOR READERS:

This implementation is intentionally simplified for educational purposes. In a real-world production environment, you would need to:

1. Add Real AI Integration:
   - Replace the hardcoded responses with actual GPT-4 API calls
   - Implement proper API key management
   - Add rate limiting and error handling
   - Add response caching

2. Enhance Bias Detection:
   - Replace the simple name-based demographics with proper demographic collection
   - Add more sophisticated bias detection algorithms
   - Implement statistical methods for bias analysis
   - Add intersectional bias analysis

3. Improve Safety Measures:
   - Add more comprehensive medical safety checks
   - Implement real-time medical knowledge validation
   - Add multi-language support
   - Enhance emergency detection

4. Expand Monitoring:
   - Implement real-time bias monitoring
   - Add comprehensive audit logging
   - Set up alerting systems
   - Add performance monitoring

Remember: This is a starting point. Real-world medical AI systems require extensive testing, validation, and continuous monitoring to ensure safety and fairness.
""" 